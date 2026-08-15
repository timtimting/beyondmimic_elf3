"""Replay an ELF3 motion CSV file and upload the generated NPZ to WandB.

.. code-block:: bash

    # Usage
    python scripts/csv_to_npz_elf3.py --input_file ttzw.csv --input_fps 30 --output_fps 50
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import numpy as np
from pathlib import Path
from typing import Any, Literal

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Replay motion from csv file and output to npz file.")
parser.add_argument("--input_file", type=str, required=True, help="The path to the input motion csv file.")
parser.add_argument("--input_fps", type=int, default=30, help="The fps of the input motion.")
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help=(
        "frame range: START END (both inclusive). The frame index starts from 1. If not provided, all frames will be"
        " loaded."
    ),
)
parser.add_argument(
    "--output_name",
    type=str,
    default=None,
    help="The name of the motion artifact. Defaults to the input CSV stem.",
)
parser.add_argument(
    "--output_file",
    type=str,
    default=None,
    help="Local path to save the generated motion npz file. Defaults to the input CSV path with .npz suffix.",
)
parser.add_argument(
    "--video_file",
    type=str,
    default=None,
    help="Local path to save the replay video. Defaults to the output NPZ path with .mp4 suffix.",
)
parser.add_argument("--no_video", action="store_true", help="Disable automatic original-speed replay video export.")
parser.add_argument("--video_width", type=int, default=1280, help="Replay video width.")
parser.add_argument("--video_height", type=int, default=720, help="Replay video height.")
parser.add_argument("--video_focal_length", type=float, default=18.0, help="Replay video camera focal length.")
parser.add_argument(
    "--video_horizontal_aperture",
    type=float,
    default=24.0,
    help="Replay video camera horizontal aperture.",
)
parser.add_argument("--output_fps", type=int, default=50, help="The fps of the output motion.")
parser.add_argument(
    "--root_z_offset",
    type=float,
    default=-0.34,
    help="Constant offset added to the CSV root z before interpolation. Matches the mjlab ELF3 converter default.",
)
parser.add_argument(
    "--quat_order",
    type=str,
    default="auto",
    choices=("auto", "wxyz", "xyzw"),
    help="Quaternion order in the CSV root orientation columns.",
)
parser.add_argument(
    "--no_auto_ground_align",
    action="store_false",
    dest="auto_ground_align",
    help="Disable automatic foot-to-ground root height alignment.",
)
parser.set_defaults(auto_ground_align=True)
parser.add_argument("--ground_height", type=float, default=0.0, help="World-frame ground height used for alignment.")
parser.add_argument("--foot_clearance", type=float, default=0.002, help="Target foot-bottom clearance above ground.")
parser.add_argument(
    "--align_sample_frames",
    type=int,
    default=60,
    help="Number of uniformly-spaced motion frames sampled for robust ground alignment.",
)
parser.add_argument(
    "--camera_view",
    type=str,
    default="fixed",
    choices=("fixed", "free"),
    help="Viewport camera mode. 'fixed' sets an initial robot-centered view; 'free' leaves the viewport camera untouched.",
)
parser.add_argument(
    "--camera_eye_offset",
    nargs=3,
    type=float,
    default=(3.4, 3.4, 1.25),
    metavar=("X", "Y", "Z"),
    help="Fixed camera eye offset from the robot-centered look-at point.",
)
parser.add_argument(
    "--no_video_camera_follow",
    action="store_false",
    dest="video_camera_follow",
    help="Disable per-frame video camera tracking.",
)
parser.set_defaults(video_camera_follow=True)
parser.add_argument(
    "--video_camera_follow_target",
    choices=("root", "bbox"),
    default="root",
    help="Target used by the video camera follow logic. root is smoother; bbox keeps the full-body center.",
)
parser.add_argument(
    "--video_camera_follow_tau",
    type=float,
    default=0.35,
    help="Low-pass time constant in seconds for video camera follow. Use 0 for no smoothing.",
)
parser.add_argument(
    "--video_camera_root_height",
    type=float,
    default=0.25,
    help="Look-at height offset above robot root when --video_camera_follow_target root is used.",
)
parser.add_argument("--no_wandb", action="store_true", help="Save locally without uploading to WandB.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
if args_cli.input_file is None:
    parser.error("--input_file is required")
input_path = Path(args_cli.input_file)
if args_cli.output_name is None:
    args_cli.output_name = input_path.stem
if args_cli.output_file is None:
    args_cli.output_file = str(input_path.with_suffix(".npz"))
if args_cli.no_video:
    args_cli.video_file = None
else:
    if args_cli.video_file is None:
        args_cli.video_file = str(Path(args_cli.output_file).with_suffix(".mp4"))
    args_cli.enable_cameras = True
print(f"[INFO] Using input CSV fps: {args_cli.input_fps:g}")

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_conjugate, quat_mul, quat_slerp

##
# Pre-defined configs
##
from whole_body_tracking.robots.elf3 import ELF3_ACTUATED_JOINT_NAMES, ELF3_CFG


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # articulation
    robot: ArticulationCfg = ELF3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        input_fps: int,
        output_fps: int,
        device: torch.device,
        frame_range: tuple[int, int] | None,
        quat_order: Literal["auto", "wxyz", "xyzw"],
        root_z_offset: float,
    ):
        self.motion_file = motion_file
        self.input_fps = input_fps
        self.output_fps = output_fps
        self.input_dt = 1.0 / self.input_fps
        self.output_dt = 1.0 / self.output_fps
        self.current_idx = 0
        self.device = device
        self.frame_range = frame_range
        self.quat_order = quat_order
        self.root_z_offset = root_z_offset
        self._load_motion()
        self._interpolate_motion()
        self._compute_velocities()

    def _load_motion(self):
        """Loads the motion from the csv file."""
        if self.frame_range is None:
            motion = torch.from_numpy(np.loadtxt(self.motion_file, delimiter=","))
        else:
            motion = torch.from_numpy(
                np.loadtxt(
                    self.motion_file,
                    delimiter=",",
                    skiprows=self.frame_range[0] - 1,
                    max_rows=self.frame_range[1] - self.frame_range[0] + 1,
                )
            )
        motion = motion.to(torch.float32).to(self.device)
        motion[:, 2] += self.root_z_offset
        self.motion_base_poss_input = motion[:, :3]
        self.motion_base_rots_input = motion[:, 3:7]
        resolved_quat_order = self._resolve_quat_order(self.motion_base_rots_input)
        if resolved_quat_order == "xyzw":
            self.motion_base_rots_input = self.motion_base_rots_input[:, [3, 0, 1, 2]]  # convert to wxyz
        self.motion_dof_poss_input = motion[:, 7:]

        self.input_frames = motion.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt
        print(f"Motion loaded ({self.motion_file}), duration: {self.duration} sec, frames: {self.input_frames}")

    def _resolve_quat_order(self, raw_quat: torch.Tensor) -> Literal["wxyz", "xyzw"]:
        if self.quat_order in ("wxyz", "xyzw"):
            print(f"[INFO] Using quaternion order: {self.quat_order}")
            return self.quat_order

        num_frames = min(raw_quat.shape[0], 100)
        sample = raw_quat[:num_frames]
        score_wxyz = sample[:, 0].abs().mean().item()
        score_xyzw = sample[:, 3].abs().mean().item()
        resolved = "xyzw" if score_xyzw > score_wxyz else "wxyz"
        print(
            "[INFO] Auto-detected quaternion order: "
            f"{resolved} (|w| score: wxyz={score_wxyz:.4f}, xyzw={score_xyzw:.4f})"
        )
        return resolved

    def _interpolate_motion(self):
        """Interpolates the motion to the output fps."""
        times = torch.arange(0, self.duration, self.output_dt, device=self.device, dtype=torch.float32)
        self.output_frames = times.shape[0]
        index_0, index_1, blend = self._compute_frame_blend(times)
        self.motion_base_poss = self._lerp(
            self.motion_base_poss_input[index_0],
            self.motion_base_poss_input[index_1],
            blend.unsqueeze(1),
        )
        self.motion_base_rots = self._slerp(
            self.motion_base_rots_input[index_0],
            self.motion_base_rots_input[index_1],
            blend,
        )
        self.motion_dof_poss = self._lerp(
            self.motion_dof_poss_input[index_0],
            self.motion_dof_poss_input[index_1],
            blend.unsqueeze(1),
        )
        print(
            f"Motion interpolated, input frames: {self.input_frames}, input fps: {self.input_fps}, output frames:"
            f" {self.output_frames}, output fps: {self.output_fps}"
        )

    def _lerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Linear interpolation between two tensors."""
        return a * (1 - blend) + b * blend

    def _slerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Spherical linear interpolation between two quaternions."""
        slerped_quats = torch.zeros_like(a)
        for i in range(a.shape[0]):
            slerped_quats[i] = quat_slerp(a[i], b[i], float(blend[i]))
        return slerped_quats

    def _compute_frame_blend(self, times: torch.Tensor) -> torch.Tensor:
        """Computes the frame blend for the motion."""
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.full_like(index_0, self.input_frames - 1))
        blend = phase * (self.input_frames - 1) - index_0
        return index_0, index_1, blend

    def _compute_velocities(self):
        """Computes the velocities of the motion."""
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)

    def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
        """Computes the derivative of a sequence of SO3 rotations.

        Args:
            rotations: shape (B, 4).
            dt: time step.
        Returns:
            shape (B, 3).
        """
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)

        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
        omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)  # repeat first and last sample
        return omega

    def get_next_state(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Gets the next state of the motion."""
        state = (
            self.motion_base_poss[self.current_idx : self.current_idx + 1],
            self.motion_base_rots[self.current_idx : self.current_idx + 1],
            self.motion_base_lin_vels[self.current_idx : self.current_idx + 1],
            self.motion_base_ang_vels[self.current_idx : self.current_idx + 1],
            self.motion_dof_poss[self.current_idx : self.current_idx + 1],
            self.motion_dof_vels[self.current_idx : self.current_idx + 1],
        )
        self.current_idx += 1
        reset_flag = False
        if self.current_idx >= self.output_frames:
            self.current_idx = 0
            reset_flag = True
        return state, reset_flag


ELF3_FOOT_CAPSULE_ENDPOINTS = (
    (-0.06, -0.03, -0.03),
    (0.12, -0.03, -0.03),
    (-0.07, -0.02, -0.03),
    (0.13, -0.02, -0.03),
    (-0.075, -0.01, -0.03),
    (0.135, -0.01, -0.03),
    (-0.08, 0.0, -0.03),
    (0.14, 0.0, -0.03),
    (-0.075, 0.01, -0.03),
    (0.135, 0.01, -0.03),
    (-0.07, 0.02, -0.03),
    (0.13, 0.02, -0.03),
    (-0.06, 0.03, -0.03),
    (0.12, 0.03, -0.03),
)
ELF3_FOOT_CAPSULE_RADIUS = 0.01


def _write_motion_state(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
    robot,
    robot_joint_indexes: list[int],
    motion_base_pos: torch.Tensor,
    motion_base_rot: torch.Tensor,
    motion_base_lin_vel: torch.Tensor,
    motion_base_ang_vel: torch.Tensor,
    motion_dof_pos: torch.Tensor,
    motion_dof_vel: torch.Tensor,
) -> torch.Tensor:
    root_states = robot.data.default_root_state.clone()
    root_states[:, :3] = motion_base_pos
    root_states[:, :2] += scene.env_origins[:, :2]
    root_states[:, 3:7] = motion_base_rot
    root_states[:, 7:10] = motion_base_lin_vel
    root_states[:, 10:] = motion_base_ang_vel
    robot.write_root_state_to_sim(root_states)

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, robot_joint_indexes] = motion_dof_pos
    joint_vel[:, robot_joint_indexes] = motion_dof_vel
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    sim.forward()
    scene.update(sim.get_physics_dt())
    return root_states


def _estimate_root_height_shift(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
    robot,
    robot_joint_indexes: list[int],
    motion: MotionLoader,
    ground_height: float,
    foot_clearance: float,
    align_sample_frames: int,
) -> float:
    foot_body_ids, _ = robot.find_bodies(("l_ankle_x_link", "r_ankle_x_link"), preserve_order=True)
    if len(foot_body_ids) == 0:
        print("[WARN] No foot bodies found, skip auto ground alignment.")
        return 0.0

    foot_capsule_endpoints = torch.tensor(ELF3_FOOT_CAPSULE_ENDPOINTS, dtype=torch.float32, device=sim.device)
    sample_frames = min(max(align_sample_frames, 1), motion.output_frames)
    sample_ids = torch.linspace(0, motion.output_frames - 1, steps=sample_frames, device=sim.device).long()
    sample_ids = torch.unique(sample_ids)

    min_foot_heights: list[float] = []
    for frame_id in sample_ids.tolist():
        _write_motion_state(
            sim=sim,
            scene=scene,
            robot=robot,
            robot_joint_indexes=robot_joint_indexes,
            motion_base_pos=motion.motion_base_poss[frame_id : frame_id + 1],
            motion_base_rot=motion.motion_base_rots[frame_id : frame_id + 1],
            motion_base_lin_vel=motion.motion_base_lin_vels[frame_id : frame_id + 1],
            motion_base_ang_vel=motion.motion_base_ang_vels[frame_id : frame_id + 1],
            motion_dof_pos=motion.motion_dof_poss[frame_id : frame_id + 1],
            motion_dof_vel=motion.motion_dof_vels[frame_id : frame_id + 1],
        )

        foot_pos_w = robot.data.body_link_pos_w[0, foot_body_ids, :]
        foot_quat_w = robot.data.body_link_quat_w[0, foot_body_ids, :]
        foot_count = foot_pos_w.shape[0]
        point_count = foot_capsule_endpoints.shape[0]
        points_local = foot_capsule_endpoints.unsqueeze(0).expand(foot_count, -1, -1)
        quats = foot_quat_w.unsqueeze(1).expand(-1, point_count, -1)
        rotated = quat_apply(quats.reshape(-1, 4), points_local.reshape(-1, 3)).reshape(
            foot_count, point_count, 3
        )
        points_world = foot_pos_w.unsqueeze(1) + rotated

        min_foot_z = points_world[..., 2].amin().item() - ELF3_FOOT_CAPSULE_RADIUS
        min_foot_heights.append(min_foot_z)

    if len(min_foot_heights) == 0:
        print("[WARN] Failed to estimate foot height, skip auto ground alignment.")
        return 0.0

    robust_min_foot_z = float(np.percentile(np.array(min_foot_heights), 5.0))
    target_foot_z = ground_height + foot_clearance
    shift_z = target_foot_z - robust_min_foot_z
    print(
        "[INFO] Auto ground align: "
        f"foot_min_z={robust_min_foot_z:.4f}, "
        f"target={target_foot_z:.4f}, "
        f"root_z_shift={shift_z:+.4f}"
    )
    return shift_z


def _compute_robot_camera_view(
    scene: InteractiveScene,
    robot,
    fallback_lookat: np.ndarray | None = None,
    target: Literal["root", "bbox"] = "root",
):
    body_pos_w = robot.data.body_pos_w[0]
    valid_body_pos_w = body_pos_w[torch.isfinite(body_pos_w).all(dim=-1)]
    if target == "root":
        root_pos = robot.data.root_pos_w[0]
        if torch.isfinite(root_pos).all():
            lookat = root_pos.detach().cpu().numpy().copy()
            lookat[2] += args_cli.video_camera_root_height
        elif fallback_lookat is not None:
            lookat = fallback_lookat.copy()
        else:
            lookat = scene.env_origins[0].detach().cpu().numpy().copy()
            lookat += np.array([0.0, 0.0, 0.8])
    elif valid_body_pos_w.numel() == 0:
        if fallback_lookat is None:
            fallback_lookat = scene.env_origins[0].detach().cpu().numpy().copy()
            fallback_lookat += np.array([0.0, 0.0, 0.8])
        lookat = fallback_lookat.copy()
    else:
        bbox_min = valid_body_pos_w.amin(dim=0)
        bbox_max = valid_body_pos_w.amax(dim=0)
        lookat = ((bbox_min + bbox_max) * 0.5).detach().cpu().numpy()

    eye = lookat + np.array(args_cli.camera_eye_offset, dtype=np.float32)
    return eye, lookat


def _smooth_camera_lookat(
    current_lookat: np.ndarray | None,
    target_lookat: np.ndarray,
    dt: float,
):
    if current_lookat is None:
        return target_lookat.copy()
    tau = max(args_cli.video_camera_follow_tau, 0.0)
    alpha = 1.0 if tau <= 0.0 else min(1.0, dt / (tau + dt))
    return current_lookat + alpha * (target_lookat - current_lookat)


def _camera_eye_from_lookat(lookat: np.ndarray):
    return lookat + np.array(args_cli.camera_eye_offset, dtype=np.float32)


def _set_camera_from_view(camera, eye: np.ndarray, lookat: np.ndarray, device: str):
    eyes = torch.as_tensor(eye, dtype=torch.float32, device=device).unsqueeze(0)
    targets = torch.as_tensor(lookat, dtype=torch.float32, device=device).unsqueeze(0)
    camera.set_world_poses_from_view(eyes, targets)


def _compute_initial_camera_view(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
    robot,
    robot_joint_indexes: list[int],
    motion: MotionLoader,
):
    _write_motion_state(
        sim=sim,
        scene=scene,
        robot=robot,
        robot_joint_indexes=robot_joint_indexes,
        motion_base_pos=motion.motion_base_poss[0:1],
        motion_base_rot=motion.motion_base_rots[0:1],
        motion_base_lin_vel=motion.motion_base_lin_vels[0:1],
        motion_base_ang_vel=motion.motion_base_ang_vels[0:1],
        motion_dof_pos=motion.motion_dof_poss[0:1],
        motion_dof_vel=motion.motion_dof_vels[0:1],
    )
    fallback_lookat = motion.motion_base_poss[0].detach().cpu().numpy().copy()
    fallback_lookat[:2] += scene.env_origins[0, :2].detach().cpu().numpy()
    fallback_lookat += np.array([0.0, 0.0, 0.45])
    return _compute_robot_camera_view(scene, robot, fallback_lookat=fallback_lookat, target="bbox")


def _set_initial_camera_view(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
    robot,
    robot_joint_indexes: list[int],
    motion: MotionLoader,
):
    eye, lookat = _compute_initial_camera_view(sim, scene, robot, robot_joint_indexes, motion)
    sim.set_camera_view(eye, lookat)
    return eye, lookat


class CameraVideoRecorder:
    """Encodes RGB camera frames at the motion fps."""

    def __init__(
        self,
        output_file: str | None,
        fps: int,
    ):
        self.output_file = Path(output_file).expanduser() if output_file else None
        self.fps = fps
        self.enabled = self.output_file is not None
        self._writer = None
        self._frame_count = 0

    def start(self):
        if not self.enabled or self.output_file is None:
            return

        try:
            import imageio.v2 as imageio
        except Exception as exc:
            print(f"[WARN]: Video export disabled; failed to import imageio: {exc}")
            self.enabled = False
            return

        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._writer = imageio.get_writer(
                str(self.output_file),
                fps=self.fps,
                codec="libx264",
                macro_block_size=2,
            )
        except Exception as exc:
            print(f"[WARN]: Video export disabled; failed to open video writer: {exc}")
            self.enabled = False
            return
        print(f"[INFO]: Recording original-speed replay video to: {self.output_file} ({self.fps:g} fps)")

    def capture_frame(self, camera, dt: float):
        if not self.enabled or self._writer is None or camera is None:
            return

        try:
            camera.update(dt, force_recompute=True)
            frame = camera.data.output.get("rgb")
            if frame is None:
                print("[WARN]: Video export disabled; camera did not produce rgb frames.")
                self.discard()
                return
            frame_np = frame[0].detach().cpu().numpy()
            if frame_np.ndim == 3 and frame_np.shape[-1] == 4:
                frame_np = frame_np[..., :3]
            if frame_np.dtype != np.uint8:
                frame_np = np.clip(frame_np, 0, 255).astype(np.uint8)
            self._writer.append_data(frame_np)
            self._frame_count += 1
        except Exception as exc:
            print(f"[WARN]: Video export disabled after camera capture failure: {exc}")
            self.discard()

    def finalize(self):
        if not self.enabled or self.output_file is None:
            return

        if self._writer is not None:
            self._writer.close()
            self._writer = None

        if self._frame_count == 0:
            print("[WARN]: No video frames were captured.")
            if self.output_file.is_file():
                self.output_file.unlink()
            self.discard()
            return

        print(f"[INFO]: Replay video saved to: {self.output_file}")

    def discard(self):
        self.enabled = False
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene, joint_names: list[str]):
    """Runs the simulation loop."""
    # Load motion
    motion = MotionLoader(
        motion_file=args_cli.input_file,
        input_fps=args_cli.input_fps,
        output_fps=args_cli.output_fps,
        device=sim.device,
        frame_range=args_cli.frame_range,
        quat_order=args_cli.quat_order,
        root_z_offset=args_cli.root_z_offset,
    )

    # Extract scene entities
    robot = scene["robot"]
    robot_joint_indexes = robot.find_joints(joint_names, preserve_order=True)[0]

    if args_cli.auto_ground_align:
        shift_z = _estimate_root_height_shift(
            sim=sim,
            scene=scene,
            robot=robot,
            robot_joint_indexes=robot_joint_indexes,
            motion=motion,
            ground_height=args_cli.ground_height,
            foot_clearance=args_cli.foot_clearance,
            align_sample_frames=args_cli.align_sample_frames,
        )
        motion.motion_base_poss_input[:, 2] += shift_z
        motion.motion_base_poss[:, 2] += shift_z
        scene.reset()

    camera_eye = None
    camera_lookat = None
    if args_cli.camera_view == "fixed":
        camera_eye, camera_lookat = _set_initial_camera_view(sim, scene, robot, robot_joint_indexes, motion)
    elif args_cli.video_file is not None:
        camera_eye, camera_lookat = _compute_initial_camera_view(sim, scene, robot, robot_joint_indexes, motion)
    if args_cli.video_file is not None and args_cli.video_camera_follow:
        _, camera_lookat = _compute_robot_camera_view(scene, robot, target=args_cli.video_camera_follow_target)
        camera_eye = _camera_eye_from_lookat(camera_lookat)

    video_camera = scene.sensors.get("video_camera")
    if video_camera is not None and camera_eye is not None and camera_lookat is not None:
        _set_camera_from_view(video_camera, camera_eye, camera_lookat, sim.device)
        for _ in range(3):
            sim.render()

    video_recorder = CameraVideoRecorder(
        output_file=args_cli.video_file,
        fps=args_cli.output_fps,
    )
    video_recorder.start()

    # ------- data logger -------------------------------------------------------
    log: dict[str, Any] = {
        "fps": [args_cli.output_fps],
        "joint_pos": [],
        "joint_vel": [],
        "body_pos_w": [],
        "body_quat_w": [],
        "body_lin_vel_w": [],
        "body_ang_vel_w": [],
    }
    file_saved = False
    # --------------------------------------------------------------------------

    # Simulation loop
    while simulation_app.is_running() and not file_saved:
        (
            (
                motion_base_pos,
                motion_base_rot,
                motion_base_lin_vel,
                motion_base_ang_vel,
                motion_dof_pos,
                motion_dof_vel,
            ),
            reset_flag,
        ) = motion.get_next_state()

        _write_motion_state(
            sim=sim,
            scene=scene,
            robot=robot,
            robot_joint_indexes=robot_joint_indexes,
            motion_base_pos=motion_base_pos,
            motion_base_rot=motion_base_rot,
            motion_base_lin_vel=motion_base_lin_vel,
            motion_base_ang_vel=motion_base_ang_vel,
            motion_dof_pos=motion_dof_pos,
            motion_dof_vel=motion_dof_vel,
        )
        if video_camera is not None and args_cli.video_camera_follow:
            _, target_lookat = _compute_robot_camera_view(
                scene,
                robot,
                target=args_cli.video_camera_follow_target,
            )
            camera_lookat = _smooth_camera_lookat(camera_lookat, target_lookat, sim.get_physics_dt())
            camera_eye = _camera_eye_from_lookat(camera_lookat)
            _set_camera_from_view(video_camera, camera_eye, camera_lookat, sim.device)
        sim.render()  # We don't want physics (sim.step()).

        if not file_saved:
            log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
            log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
            log["body_pos_w"].append(robot.data.body_pos_w[0, :].cpu().numpy().copy())
            log["body_quat_w"].append(robot.data.body_quat_w[0, :].cpu().numpy().copy())
            log["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0, :].cpu().numpy().copy())
            log["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0, :].cpu().numpy().copy())
            video_recorder.capture_frame(video_camera, sim.get_physics_dt())

        if reset_flag and not file_saved:
            file_saved = True
            for k in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ):
                log[k] = np.stack(log[k], axis=0)

            motion_path = args_cli.output_file or "/tmp/motion.npz"
            np.savez(motion_path, **log)
            print(f"[INFO]: Motion saved to: {motion_path}")
            video_recorder.finalize()

            if not args_cli.no_wandb:
                import wandb

                COLLECTION = args_cli.output_name
                run = wandb.init(project="csv_to_npz", name=COLLECTION)
                print(f"[INFO]: Logging motion to wandb: {COLLECTION}")
                REGISTRY = "motions"
                logged_artifact = run.log_artifact(artifact_or_path=motion_path, name=COLLECTION, type=REGISTRY)
                run.link_artifact(
                    artifact=logged_artifact,
                    target_path=f"wandb-registry-{REGISTRY}/{COLLECTION}",
                    aliases=["latest"],
                )
                print(f"[INFO]: Motion saved to wandb registry: {REGISTRY}/{COLLECTION}")
                wandb.finish()


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / args_cli.output_fps
    sim = SimulationContext(sim_cfg)
    # Design scene
    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    if args_cli.video_file is not None:
        scene_cfg.video_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/VideoCamera",
            update_period=0.0,
            data_types=["rgb"],
            width=args_cli.video_width,
            height=args_cli.video_height,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=args_cli.video_focal_length,
                focus_distance=400.0,
                horizontal_aperture=args_cli.video_horizontal_aperture,
                clipping_range=(0.1, 20.0),
            ),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        )
    scene = InteractiveScene(scene_cfg)
    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(
        sim,
        scene,
        joint_names=ELF3_ACTUATED_JOINT_NAMES,
    )


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
