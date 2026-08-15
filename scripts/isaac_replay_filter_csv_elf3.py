"""Filter an ELF3 CSV motion by replaying it in Isaac Sim.

This is a second-stage cleaner for motions that already passed the lightweight
CSV preprocessor. It loads the real ELF3 articulation, writes every CSV frame to
the simulator, reads actual link positions, and removes or interpolates frames
that look physically unsafe.

It checks:

* foot capsule ground penetration
* non-foot link origins going below the ground plane
* feet being too close at similar heights
* knees being too close
* optional coarse self-collision risk based on non-adjacent link-center distance
* optional kinematic jumps between CSV frames

The output is still a CSV in the same convention as the input. It does not apply
``root_z_offset`` to the saved file; the offset is only used to match the replay
convention in ``scripts/csv_to_npz_elf3.py``.

Example:

    /home/cheng/anaconda3/envs/mimic/bin/python scripts/isaac_replay_filter_csv_elf3.py \
        --input_file inputs/shuishou_clean.csv \
        --output_file inputs/shuishou_clean_isaac.csv \
        --report_file inputs/shuishou_clean_isaac.report.json \
        --headless
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from isaaclab.app import AppLauncher


def default_isaac_output_path(input_file: Path) -> Path:
    suffix = input_file.suffix or ".csv"
    return input_file.with_name(f"{input_file.stem}_isaac{suffix}")


parser = argparse.ArgumentParser(
    description="Replay and filter an ELF3 CSV motion in Isaac Sim.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--input_file", type=Path, default=None, help="输入 CSV 文件路径。")
parser.add_argument(
    "--output_file",
    type=Path,
    default=None,
    help="输出 CSV 文件路径；不填时在输入文件名后追加 _isaac，例如 shuishou_clean.csv -> shuishou_clean_isaac.csv。",
)
parser.add_argument("--report_file", type=Path, default=None, help="可选 JSON 报告路径，用来记录坏帧数量、原因和样例。")
parser.add_argument("--input_fps", type=float, default=30.0, help="输入 CSV 的帧率，用于时间戳、速度突变检测和仿真 dt。")
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help="只处理指定帧区间，1-based 且左右闭区间；不填则处理全部帧。",
)
parser.add_argument(
    "--quat_order",
    choices=("auto", "wxyz", "xyzw"),
    default="auto",
    help="CSV 中 root 四元数列的顺序；auto 会根据 w 分量大小猜测。",
)
parser.add_argument(
    "--root_z_offset",
    type=float,
    default=-0.34,
    help="replay 时临时加到 CSV root z 的偏移，保持和 csv_to_npz_elf3.py 一致；不会写回输出 CSV。",
)
parser.add_argument("--ground_height", type=float, default=0.0, help="世界坐标系地面高度，单位 m。")
parser.add_argument("--foot_clearance", type=float, default=0.002, help="自动地面对齐时希望脚底高出地面的安全余量，单位 m。")
parser.add_argument("--align_sample_frames", type=int, default=80, help="自动地面对齐时用于估计脚底最低点的采样帧数。")
parser.add_argument("--no_auto_ground_align", action="store_false", dest="auto_ground_align", help="关闭自动脚底到地面对齐。")
parser.set_defaults(auto_ground_align=True)
parser.add_argument("--max_passes", type=int, default=3, help="坏帧检测和修复最多迭代次数。")
parser.add_argument(
    "--bad_frame_action",
    choices=("remove", "interpolate"),
    default="remove",
    help="检测到坏帧后的处理方式：remove 删除，interpolate 用前后好帧线性插值。",
)
parser.add_argument("--max_remove_fraction", type=float, default=0.15, help="最多允许删除的帧比例，防止阈值过严删掉大段动作。")
parser.add_argument("--max_bad_frames_per_pass", type=int, default=600, help="单轮最多允许检测到的坏帧数，超过则停止以避免误删。")

parser.add_argument("--foot_penetration_tolerance", type=float, default=0.015, help="脚底 capsule 允许低于地面的容差，单位 m。")
parser.add_argument("--body_ground_margin", type=float, default=0.03, help="非脚 link 原点允许低于地面的容差，单位 m。")
parser.add_argument("--min_foot_xy_distance", type=float, default=0.05, help="双脚同高度时允许的最小 XY 距离，低于该值会判为踩脚风险，单位 m。")
parser.add_argument("--same_height_threshold", type=float, default=0.08, help="判断双脚是否处于近似同高度的 z 差阈值，单位 m。")
parser.add_argument("--min_knee_distance", type=float, default=0.09, help="双膝 link 原点最小距离，低于该值会判为膝部过近，单位 m。")
parser.add_argument(
    "--min_body_distance",
    type=float,
    default=0.0,
    help="可选的粗略非相邻 link 原点最小距离阈值；<=0 表示关闭该检查，单位 m。",
)
parser.add_argument("--check_kinematic_jumps", action="store_true", help="额外检查 CSV 相邻帧 root/关节/姿态突变。")
# parser.add_argument("--max_root_xy_step", type=float, default=0.08, help="启用突变检查时，相邻帧 root XY 最大位移阈值，单位 m。")
parser.add_argument("--max_root_xy_step", type=float, default=0.0001, help="启用突变检查时，相邻帧 root XY 最大位移阈值，单位 m。")
parser.add_argument("--max_root_z_step", type=float, default=0.06, help="启用突变检查时，相邻帧 root Z 最大高度变化阈值，单位 m。")
parser.add_argument("--max_joint_step", type=float, default=0.35, help="启用突变检查时，相邻帧任一关节最大角度变化阈值，单位 rad。")
parser.add_argument("--max_quat_angle_deg", type=float, default=25.0, help="启用突变检查时，相邻帧 root 姿态最大旋转角阈值，单位 deg。")
parser.add_argument("--camera_view", choices=("fixed", "free"), default="fixed", help="Isaac viewport 摄像机模式；fixed 设置初始机器人视角，free 保持默认视角。")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.input_file is None:
    parser.error("--input_file is required")

if args_cli.output_file is None:
    args_cli.output_file = default_isaac_output_path(args_cli.input_file)
print(f"[INFO] Using input CSV fps: {args_cli.input_fps:g}")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_apply

from whole_body_tracking.robots.elf3 import ELF3_ACTUATED_JOINT_NAMES, ELF3_CFG


@configclass
class ReplayFilterSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    robot: ArticulationCfg = ELF3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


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

ADJACENT_LINK_PREFIXES = (
    ("l_hip", "l_knee"),
    ("l_knee", "l_ankle"),
    ("r_hip", "r_knee"),
    ("r_knee", "r_ankle"),
    ("l_shoulder", "l_elbow"),
    ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"),
    ("r_elbow", "r_wrist"),
    ("waist", "torso"),
)


def _first_line_is_numeric(path: Path) -> bool:
    first_line = path.read_text().splitlines()[0]
    try:
        [float(item) for item in first_line.split(",")]
    except ValueError:
        return False
    return True


def load_csv(path: Path) -> tuple[np.ndarray, str | None]:
    has_header = not _first_line_is_numeric(path)
    header = path.read_text().splitlines()[0] if has_header else None
    data = np.loadtxt(path, delimiter=",", skiprows=1 if has_header else 0)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 8:
        raise ValueError(f"Expected at least 8 columns, got {data.shape[1]} in {path}")
    return data.astype(np.float64, copy=False), header


def save_csv(path: Path, data: np.ndarray, header: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"delimiter": ",", "fmt": "%.18e"}
    if header:
        kwargs["header"] = header
        kwargs["comments"] = ""
    np.savetxt(path, data, **kwargs)


def detect_quat_order(raw_quat: np.ndarray, requested: str) -> Literal["wxyz", "xyzw"]:
    if requested in ("wxyz", "xyzw"):
        return requested
    sample = raw_quat[: min(len(raw_quat), 200)]
    score_wxyz = float(np.mean(np.abs(sample[:, 0])))
    score_xyzw = float(np.mean(np.abs(sample[:, 3])))
    return "xyzw" if score_xyzw > score_wxyz else "wxyz"


def to_wxyz(raw_quat: np.ndarray, order: Literal["wxyz", "xyzw"]) -> np.ndarray:
    if order == "wxyz":
        return raw_quat.copy()
    return raw_quat[:, [3, 0, 1, 2]].copy()


def from_wxyz(quat: np.ndarray, order: Literal["wxyz", "xyzw"]) -> np.ndarray:
    if order == "wxyz":
        return quat.copy()
    return quat[:, [1, 2, 3, 0]].copy()


def normalize_quat(quat: np.ndarray) -> np.ndarray:
    out = quat.copy()
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    invalid = norm[:, 0] < 1.0e-8
    norm[invalid] = 1.0
    out = out / norm
    out[invalid] = np.array([1.0, 0.0, 0.0, 0.0])
    for i in range(1, len(out)):
        if float(np.dot(out[i - 1], out[i])) < 0.0:
            out[i] *= -1.0
    return out


def quat_step_angles(quat_wxyz: np.ndarray) -> np.ndarray:
    if len(quat_wxyz) < 2:
        return np.zeros(0)
    dot = np.sum(quat_wxyz[:-1] * quat_wxyz[1:], axis=1)
    dot = np.clip(np.abs(dot), -1.0, 1.0)
    return 2.0 * np.arccos(dot)


def contiguous_runs(indices: np.ndarray) -> list[tuple[int, int]]:
    if len(indices) == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(indices[0])
    last = int(indices[0])
    for value in indices[1:]:
        value = int(value)
        if value == last + 1:
            last = value
        else:
            runs.append((start, last))
            start = last = value
    runs.append((start, last))
    return runs


def prepare_motion(data: np.ndarray, quat_order: Literal["wxyz", "xyzw"], device: str):
    root_pos = torch.tensor(data[:, :3], dtype=torch.float32, device=device)
    root_pos[:, 2] += float(args_cli.root_z_offset)
    root_quat = torch.tensor(normalize_quat(to_wxyz(data[:, 3:7], quat_order)), dtype=torch.float32, device=device)
    joint_pos = torch.tensor(data[:, 7:], dtype=torch.float32, device=device)
    zeros_root_lin = torch.zeros((len(data), 3), dtype=torch.float32, device=device)
    zeros_root_ang = torch.zeros((len(data), 3), dtype=torch.float32, device=device)
    zeros_joint_vel = torch.zeros_like(joint_pos)
    return root_pos, root_quat, zeros_root_lin, zeros_root_ang, joint_pos, zeros_joint_vel


def write_motion_frame(
    sim: SimulationContext,
    scene: InteractiveScene,
    robot,
    robot_joint_indexes: list[int],
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_pos_ref: torch.Tensor,
    joint_vel_ref: torch.Tensor,
) -> None:
    root_states = robot.data.default_root_state.clone()
    root_states[:, :3] = root_pos.unsqueeze(0)
    root_states[:, :2] += scene.env_origins[:, :2]
    root_states[:, 3:7] = root_quat.unsqueeze(0)
    root_states[:, 7:10] = root_lin_vel.unsqueeze(0)
    root_states[:, 10:] = root_ang_vel.unsqueeze(0)
    robot.write_root_state_to_sim(root_states)

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, robot_joint_indexes] = joint_pos_ref.unsqueeze(0)
    joint_vel[:, robot_joint_indexes] = joint_vel_ref.unsqueeze(0)
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    sim.forward()
    scene.update(sim.get_physics_dt())


def foot_capsule_min_z(robot, foot_body_ids: list[int], foot_points_local: torch.Tensor) -> tuple[float, list[float]]:
    foot_pos_w = robot.data.body_link_pos_w[0, foot_body_ids, :]
    foot_quat_w = robot.data.body_link_quat_w[0, foot_body_ids, :]
    foot_count = foot_pos_w.shape[0]
    point_count = foot_points_local.shape[0]
    points_local = foot_points_local.unsqueeze(0).expand(foot_count, -1, -1)
    quats = foot_quat_w.unsqueeze(1).expand(-1, point_count, -1)
    rotated = quat_apply(quats.reshape(-1, 4), points_local.reshape(-1, 3)).reshape(foot_count, point_count, 3)
    points_world = foot_pos_w.unsqueeze(1) + rotated
    min_z_by_foot = points_world[..., 2].amin(dim=1) - ELF3_FOOT_CAPSULE_RADIUS
    return float(min_z_by_foot.amin().item()), [float(v) for v in min_z_by_foot.detach().cpu().tolist()]


def estimate_ground_align_shift(
    sim: SimulationContext,
    scene: InteractiveScene,
    robot,
    robot_joint_indexes: list[int],
    motion_tensors,
    foot_body_ids: list[int],
    foot_points_local: torch.Tensor,
) -> float:
    if not args_cli.auto_ground_align:
        return 0.0
    root_pos, root_quat, root_lin_vel, root_ang_vel, joint_pos, joint_vel = motion_tensors
    sample_frames = min(max(int(args_cli.align_sample_frames), 1), root_pos.shape[0])
    sample_ids = torch.linspace(0, root_pos.shape[0] - 1, steps=sample_frames, device=sim.device).long()
    sample_ids = torch.unique(sample_ids)

    min_foot_heights: list[float] = []
    for frame_id in sample_ids.tolist():
        write_motion_frame(
            sim,
            scene,
            robot,
            robot_joint_indexes,
            root_pos[frame_id],
            root_quat[frame_id],
            root_lin_vel[frame_id],
            root_ang_vel[frame_id],
            joint_pos[frame_id],
            joint_vel[frame_id],
        )
        min_foot_z, _ = foot_capsule_min_z(robot, foot_body_ids, foot_points_local)
        min_foot_heights.append(min_foot_z)

    if not min_foot_heights:
        return 0.0
    robust_min_foot_z = float(np.percentile(np.array(min_foot_heights), 5.0))
    shift_z = float(args_cli.ground_height + args_cli.foot_clearance - robust_min_foot_z)
    return shift_z


def is_adjacent_pair(name_a: str, name_b: str) -> bool:
    if name_a == name_b:
        return True
    for first, second in ADJACENT_LINK_PREFIXES:
        if (name_a.startswith(first) and name_b.startswith(second)) or (
            name_a.startswith(second) and name_b.startswith(first)
        ):
            return True
    return False


def build_body_distance_pairs(robot, exclude_body_ids: set[int]) -> list[tuple[int, int, str, str]]:
    names = robot.data.body_names
    pairs: list[tuple[int, int, str, str]] = []
    if args_cli.min_body_distance <= 0.0:
        return pairs
    for i, name_i in enumerate(names):
        if i in exclude_body_ids or "ankle" in name_i:
            continue
        for j in range(i + 1, len(names)):
            name_j = names[j]
            if j in exclude_body_ids or "ankle" in name_j:
                continue
            if is_adjacent_pair(name_i, name_j):
                continue
            if name_i.startswith("torso") or name_j.startswith("torso"):
                continue
            pairs.append((i, j, name_i, name_j))
    return pairs


def detect_kinematic_bad_frames(data: np.ndarray, quat_order: Literal["wxyz", "xyzw"]) -> np.ndarray:
    if not args_cli.check_kinematic_jumps or len(data) < 2:
        return np.zeros(len(data), dtype=bool)
    root = data[:, :3]
    joints = data[:, 7:]
    quat = normalize_quat(to_wxyz(data[:, 3:7], quat_order))
    root_xy_step = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1)
    root_z_step = np.abs(np.diff(root[:, 2], axis=0))
    joint_step = np.max(np.abs(np.diff(joints, axis=0)), axis=1) if joints.size else np.zeros(len(data) - 1)
    quat_step = quat_step_angles(quat)

    bad_edges = (
        (root_xy_step > args_cli.max_root_xy_step)
        | (root_z_step > args_cli.max_root_z_step)
        | (joint_step > args_cli.max_joint_step)
        | (quat_step > math.radians(args_cli.max_quat_angle_deg))
    )
    bad_frames = np.zeros(len(data), dtype=bool)
    for start, end in contiguous_runs(np.flatnonzero(bad_edges)):
        if start == 0:
            bad_frames[: end + 1] = True
        elif end >= len(data) - 2:
            bad_frames[start + 1 :] = True
        else:
            bad_frames[start + 1 : end + 1] = True
    return bad_frames


def validate_motion_pass(
    sim: SimulationContext,
    scene: InteractiveScene,
    robot,
    robot_joint_indexes: list[int],
    data: np.ndarray,
    quat_order: Literal["wxyz", "xyzw"],
    report_samples: int = 20,
) -> tuple[np.ndarray, dict[str, Any]]:
    motion_tensors = prepare_motion(data, quat_order, sim.device)
    root_pos, root_quat, root_lin_vel, root_ang_vel, joint_pos, joint_vel = motion_tensors

    foot_body_ids, _ = robot.find_bodies(("l_ankle_x_link", "r_ankle_x_link"), preserve_order=True)
    knee_body_ids, _ = robot.find_bodies(("l_knee_y_link", "r_knee_y_link"), preserve_order=True)
    foot_body_ids = list(foot_body_ids)
    knee_body_ids = list(knee_body_ids)
    foot_points_local = torch.tensor(ELF3_FOOT_CAPSULE_ENDPOINTS, dtype=torch.float32, device=sim.device)

    shift_z = estimate_ground_align_shift(
        sim, scene, robot, robot_joint_indexes, motion_tensors, foot_body_ids, foot_points_local
    )
    scene.reset()

    bad_frames = detect_kinematic_bad_frames(data, quat_order)
    reasons: dict[str, int] = {
        "kinematic_jump": int(np.count_nonzero(bad_frames)),
        "foot_ground_penetration": 0,
        "body_ground_penetration": 0,
        "feet_too_close": 0,
        "knees_too_close": 0,
        "body_pair_too_close": 0,
    }
    samples: list[dict[str, Any]] = []

    exclude_body_ids = set(foot_body_ids + knee_body_ids)
    body_pairs = build_body_distance_pairs(robot, exclude_body_ids)
    body_names = robot.data.body_names

    non_foot_body_ids = [i for i in range(len(body_names)) if i not in set(foot_body_ids) and "ankle" not in body_names[i]]

    for frame_id in range(root_pos.shape[0]):
        replay_root_pos = root_pos[frame_id].clone()
        replay_root_pos[2] += shift_z
        write_motion_frame(
            sim,
            scene,
            robot,
            robot_joint_indexes,
            replay_root_pos,
            root_quat[frame_id],
            root_lin_vel[frame_id],
            root_ang_vel[frame_id],
            joint_pos[frame_id],
            joint_vel[frame_id],
        )

        frame_reasons: list[str] = []
        min_foot_z, foot_min_z_by_side = foot_capsule_min_z(robot, foot_body_ids, foot_points_local)
        if min_foot_z < args_cli.ground_height - args_cli.foot_penetration_tolerance:
            frame_reasons.append("foot_ground_penetration")

        body_pos = robot.data.body_link_pos_w[0]
        if non_foot_body_ids:
            min_body_z = float(body_pos[non_foot_body_ids, 2].amin().item())
        else:
            min_body_z = float(body_pos[:, 2].amin().item())
        if min_body_z < args_cli.ground_height - args_cli.body_ground_margin:
            frame_reasons.append("body_ground_penetration")

        if len(foot_body_ids) == 2:
            foot_pos = body_pos[foot_body_ids]
            foot_xy_dist = float(torch.linalg.norm(foot_pos[0, :2] - foot_pos[1, :2]).item())
            foot_z_delta = float(torch.abs(foot_pos[0, 2] - foot_pos[1, 2]).item())
            if foot_xy_dist < args_cli.min_foot_xy_distance and foot_z_delta < args_cli.same_height_threshold:
                frame_reasons.append("feet_too_close")
        else:
            foot_xy_dist = math.inf
            foot_z_delta = math.inf

        if len(knee_body_ids) == 2:
            knee_pos = body_pos[knee_body_ids]
            knee_dist = float(torch.linalg.norm(knee_pos[0] - knee_pos[1]).item())
            if knee_dist < args_cli.min_knee_distance:
                frame_reasons.append("knees_too_close")
        else:
            knee_dist = math.inf

        closest_body_pair = None
        closest_body_dist = math.inf
        for i, j, name_i, name_j in body_pairs:
            dist = float(torch.linalg.norm(body_pos[i] - body_pos[j]).item())
            if dist < closest_body_dist:
                closest_body_dist = dist
                closest_body_pair = (name_i, name_j)
            if dist < args_cli.min_body_distance:
                frame_reasons.append("body_pair_too_close")
                break

        if bad_frames[frame_id] and "kinematic_jump" not in frame_reasons:
            frame_reasons.append("kinematic_jump")

        if frame_reasons:
            bad_frames[frame_id] = True
            for reason in set(frame_reasons):
                reasons[reason] += 1
            if len(samples) < report_samples:
                samples.append(
                    {
                        "frame": int(frame_id),
                        "time": float(frame_id / args_cli.input_fps),
                        "reasons": sorted(set(frame_reasons)),
                        "min_foot_z": min_foot_z,
                        "foot_min_z_by_side": foot_min_z_by_side,
                        "min_body_z": min_body_z,
                        "foot_xy_dist": foot_xy_dist,
                        "foot_z_delta": foot_z_delta,
                        "knee_dist": knee_dist,
                        "closest_body_dist": closest_body_dist,
                        "closest_body_pair": closest_body_pair,
                    }
                )

    pass_report = {
        "rows": int(len(data)),
        "ground_align_shift_z": shift_z,
        "bad_frame_count": int(np.count_nonzero(bad_frames)),
        "reasons": reasons,
        "samples": samples,
    }
    return bad_frames, pass_report


def apply_bad_frame_action(data: np.ndarray, bad_frames: np.ndarray) -> tuple[np.ndarray, int]:
    bad_indices = np.flatnonzero(bad_frames)
    if len(bad_indices) == 0:
        return data, 0

    if args_cli.bad_frame_action == "remove":
        return data[~bad_frames], int(len(bad_indices))

    out = data.copy()
    remove_edge = np.zeros(len(out), dtype=bool)
    for start, end in contiguous_runs(bad_indices):
        left = start - 1
        right = end + 1
        if left < 0 or right >= len(out):
            remove_edge[start : end + 1] = True
            continue
        span = right - left
        for frame in range(start, end + 1):
            alpha = (frame - left) / float(span)
            out[frame] = (1.0 - alpha) * out[left] + alpha * out[right]
    if np.any(remove_edge):
        out = out[~remove_edge]
    return out, int(len(bad_indices))


def set_initial_camera_view(sim: SimulationContext, scene: InteractiveScene, robot) -> None:
    body_pos_w = robot.data.body_pos_w[0]
    valid = body_pos_w[torch.isfinite(body_pos_w).all(dim=-1)]
    if valid.numel() == 0:
        lookat = np.array([0.0, 0.0, 0.9])
    else:
        bbox_min = valid.amin(dim=0)
        bbox_max = valid.amax(dim=0)
        lookat = ((bbox_min + bbox_max) * 0.5).detach().cpu().numpy()
    eye = lookat + np.array([1.2, 1.2, 0.35])
    sim.set_camera_view(eye, lookat)


def run_simulator(sim: SimulationContext, scene: InteractiveScene) -> None:
    data, header = load_csv(args_cli.input_file)
    if args_cli.frame_range is not None:
        start, end = args_cli.frame_range
        data = data[start - 1 : end].copy()

    if data.shape[1] != 36:
        print(f"[WARN] Expected ELF3 CSV with 36 columns, got {data.shape[1]}. Continuing anyway.")

    quat_order = detect_quat_order(data[:, 3:7], args_cli.quat_order)
    data[:, 3:7] = from_wxyz(normalize_quat(to_wxyz(data[:, 3:7], quat_order)), quat_order)

    robot = scene["robot"]
    robot_joint_indexes = robot.find_joints(ELF3_ACTUATED_JOINT_NAMES, preserve_order=True)[0]
    if args_cli.camera_view == "fixed":
        motion_tensors = prepare_motion(data[:1], quat_order, sim.device)
        write_motion_frame(sim, scene, robot, robot_joint_indexes, *(tensor[0] for tensor in motion_tensors))
        set_initial_camera_view(sim, scene, robot)

    report: dict[str, Any] = {
        "input_file": str(args_cli.input_file),
        "output_file": str(args_cli.output_file),
        "input_fps": args_cli.input_fps,
        "input_rows": int(len(data)),
        "input_columns": int(data.shape[1]),
        "quat_order": quat_order,
        "bad_frame_action": args_cli.bad_frame_action,
        "passes": [],
    }

    max_total_remove = int(max(1, math.floor(len(data) * args_cli.max_remove_fraction)))
    total_changed = 0
    for pass_id in range(max(1, args_cli.max_passes)):
        bad_frames, pass_report = validate_motion_pass(sim, scene, robot, robot_joint_indexes, data, quat_order)
        pass_report["pass"] = pass_id
        report["passes"].append(pass_report)

        bad_count = int(np.count_nonzero(bad_frames))
        print(f"[INFO] pass={pass_id} rows={len(data)} bad_frames={bad_count} reasons={pass_report['reasons']}")
        if bad_count == 0:
            break
        if bad_count > args_cli.max_bad_frames_per_pass:
            report["stop_reason"] = (
                f"too many bad frames in one pass ({bad_count}>{args_cli.max_bad_frames_per_pass}); "
                "relax thresholds or inspect the motion"
            )
            break
        if args_cli.bad_frame_action == "remove" and total_changed + bad_count > max_total_remove:
            report["stop_reason"] = (
                f"remove cap reached ({total_changed + bad_count}>{max_total_remove}); "
                "raise --max_remove_fraction if this is intentional"
            )
            break

        data, changed = apply_bad_frame_action(data, bad_frames)
        total_changed += changed
        if len(data) < 3:
            report["stop_reason"] = "too few frames left after filtering"
            break
        data[:, 3:7] = from_wxyz(normalize_quat(to_wxyz(data[:, 3:7], quat_order)), quat_order)

    report["output_rows"] = int(len(data))
    report["removed_or_interpolated_frames"] = int(total_changed)
    report["root_xyz_first"] = data[0, :3].tolist()
    report["root_xyz_last"] = data[-1, :3].tolist()
    report["root_xyz_delta"] = (data[-1, :3] - data[0, :3]).tolist()

    save_csv(args_cli.output_file, data, header)
    if args_cli.report_file is not None:
        args_cli.report_file.parent.mkdir(parents=True, exist_ok=True)
        args_cli.report_file.write_text(json.dumps(report, indent=2, sort_keys=True))

    print(json.dumps(report, indent=2, sort_keys=True))


def main() -> None:
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / float(args_cli.input_fps)
    sim = SimulationContext(sim_cfg)
    scene_cfg = ReplayFilterSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    print("[INFO] Setup complete.")
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
