"""Preprocess ELF3 motion CSV files before converting them to NPZ.

The expected CSV layout matches ``scripts/csv_to_npz_elf3.py``:

    root_xyz(3), root_quat(4), actuated_joint_pos(29)

This script is intentionally lightweight and does not launch Isaac Sim. It fixes
problems that are visible directly in the CSV: abnormal frame jumps, global root
drift, quaternion discontinuities, joint-limit violations, and obviously unsafe
root-height drops. Exact self-collision and foot-ground penetration still need a
physics/FK pass after conversion.

Example:

    /home/cheng/anaconda3/envs/mimic/bin/python scripts/preprocess_motion_csv_elf3.py \
        --input_file inputs/shuishou.csv \
        --output_file inputs/shuishou_clean.csv \
        --xy-mode stationary \
        --outlier-action remove \
        --root-min-height-delta -0.08 \
        --smooth-window 7
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import numpy as np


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


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = REPO_ROOT / "source/whole_body_tracking/whole_body_tracking/assets/elf3/urdf/elf3.urdf"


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


def default_clean_output_path(input_file: Path) -> Path:
    suffix = input_file.suffix or ".csv"
    return input_file.with_name(f"{input_file.stem}_clean{suffix}")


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

    # Keep quaternion signs continuous so interpolation and smoothing do not flip.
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


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values
    window = int(window)
    if window % 2 == 0:
        window += 1
    window = min(window, len(values) if len(values) % 2 == 1 else len(values) - 1)
    if window <= 1:
        return values
    pad = window // 2
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(values, [(pad, pad), *([(0, 0)] * (values.ndim - 1))], mode="edge")
    flat = padded.reshape(padded.shape[0], -1)
    smoothed = np.stack([np.convolve(flat[:, i], kernel, mode="valid") for i in range(flat.shape[1])], axis=1)
    return smoothed.reshape(values.shape)


def robust_threshold(values: np.ndarray, hard_limit: float, floor: float, robust_mult: float) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return hard_limit
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    sigma = 1.4826 * mad
    robust = max(floor, median + robust_mult * sigma)
    return min(hard_limit, robust)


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


def detect_bad_edges(data: np.ndarray, quat_wxyz: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    root = data[:, :3]
    joints = data[:, 7:]
    fps = float(args.fps)

    root_xy_step = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1)
    root_z_step = np.abs(np.diff(root[:, 2], axis=0))
    joint_step = np.max(np.abs(np.diff(joints, axis=0)), axis=1) if joints.size else np.zeros(len(data) - 1)
    quat_step = quat_step_angles(quat_wxyz)

    root_xy_limit = robust_threshold(root_xy_step, args.max_root_xy_step, args.root_xy_step_floor, args.robust_mult)
    root_z_limit = robust_threshold(root_z_step, args.max_root_z_step, args.root_z_step_floor, args.robust_mult)
    joint_limit = robust_threshold(joint_step, args.max_joint_step, args.joint_step_floor, args.robust_mult)
    quat_limit = min(math.radians(args.max_quat_angle_deg), math.radians(args.quat_angle_floor_deg))
    if quat_step.size:
        quat_limit = robust_threshold(
            quat_step,
            math.radians(args.max_quat_angle_deg),
            math.radians(args.quat_angle_floor_deg),
            args.robust_mult,
        )

    bad = (
        (root_xy_step > root_xy_limit)
        | (root_z_step > root_z_limit)
        | (joint_step > joint_limit)
        | (quat_step > quat_limit)
        | (root_xy_step * fps > args.max_root_xy_speed)
        | (root_z_step * fps > args.max_root_z_speed)
        | (joint_step * fps > args.max_joint_speed)
    )
    stats = {
        "root_xy_step_limit": root_xy_limit,
        "root_z_step_limit": root_z_limit,
        "joint_step_limit": joint_limit,
        "quat_angle_limit_deg": math.degrees(quat_limit),
        "bad_edge_count": int(np.count_nonzero(bad)),
        "max_root_xy_step": float(root_xy_step.max(initial=0.0)),
        "max_root_z_step": float(root_z_step.max(initial=0.0)),
        "max_joint_step": float(joint_step.max(initial=0.0)),
        "max_quat_angle_deg": float(math.degrees(quat_step.max(initial=0.0))),
    }
    return bad, stats


def remove_outlier_frames(
    data: np.ndarray,
    quat_order: Literal["wxyz", "xyzw"],
    args: argparse.Namespace,
    report: dict,
) -> np.ndarray:
    if args.outlier_action == "none" or len(data) < 3:
        return data

    total_removed = 0
    pass_stats = []
    max_total_remove = int(max(1, math.floor(len(data) * args.max_remove_fraction)))

    for pass_id in range(args.max_outlier_passes):
        quat = normalize_quat(to_wxyz(data[:, 3:7], quat_order))
        bad_edges, stats = detect_bad_edges(data, quat, args)
        bad_indices = np.flatnonzero(bad_edges)
        stats["pass"] = pass_id
        stats["rows_before"] = int(len(data))
        pass_stats.append(stats)

        if len(bad_indices) == 0:
            break

        remove = np.zeros(len(data), dtype=bool)
        for start, end in contiguous_runs(bad_indices):
            if start == 0:
                # A start-of-file teleport usually means the initial pose is an orphan.
                remove[: end + 1] = True
            elif end >= len(data) - 2:
                remove[start + 1 :] = True
            elif args.outlier_action == "interpolate":
                left = start
                right = end + 1
                span = right - left
                for frame in range(left + 1, right):
                    alpha = (frame - left) / float(span)
                    data[frame] = (1.0 - alpha) * data[left] + alpha * data[right]
            else:
                # For an isolated corrupted frame the two adjacent edges are both bad;
                # removing the interior frame preserves the surrounding motion.
                remove[start + 1 : end + 1] = True

        if args.outlier_action == "interpolate":
            continue

        remove_count = int(np.count_nonzero(remove))
        if remove_count == 0:
            break
        if total_removed + remove_count > max_total_remove:
            report["outlier_stop_reason"] = (
                f"remove cap reached ({total_removed + remove_count}>{max_total_remove}); "
                "raise --max-remove-fraction if this is intentional"
            )
            break

        data = data[~remove]
        total_removed += remove_count

    report["outlier_passes"] = pass_stats
    report["removed_frames"] = total_removed
    return data


def parse_urdf_joint_limits(urdf_path: Path) -> dict[str, tuple[float, float]]:
    if not urdf_path.exists():
        return {}
    root = ET.parse(urdf_path).getroot()
    limits: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = joint.attrib.get("name")
        limit = joint.find("limit")
        if name is None or limit is None:
            continue
        if "lower" not in limit.attrib or "upper" not in limit.attrib:
            continue
        limits[name] = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
    return limits


def clamp_joint_limits(data: np.ndarray, args: argparse.Namespace, report: dict) -> None:
    if args.no_joint_limit_clamp or data.shape[1] <= 7:
        return
    limits = parse_urdf_joint_limits(Path(args.urdf))
    if not limits:
        report["joint_limit_warning"] = f"No limits loaded from {args.urdf}"
        return

    joints = data[:, 7:]
    clipped_total = 0
    clipped_by_joint: dict[str, int] = {}
    for idx, name in enumerate(ELF3_ACTUATED_JOINT_NAMES[: joints.shape[1]]):
        if name not in limits:
            continue
        lo, hi = limits[name]
        lo += args.joint_limit_margin
        hi -= args.joint_limit_margin
        if lo >= hi:
            lo, hi = limits[name]
        before = joints[:, idx].copy()
        joints[:, idx] = np.clip(joints[:, idx], lo, hi)
        count = int(np.count_nonzero(np.abs(before - joints[:, idx]) > 1.0e-9))
        if count:
            clipped_by_joint[name] = count
            clipped_total += count
    report["joint_limit_clipped_values"] = clipped_total
    report["joint_limit_clipped_by_joint"] = clipped_by_joint


def apply_xy_mode(data: np.ndarray, mode: str, recenter_xy: bool, report: dict) -> None:
    root_xy_before = data[:, :2].copy()
    first_xy = root_xy_before[0].copy()
    if mode == "keep":
        pass
    elif mode == "stationary":
        data[:, :2] = first_xy
    elif mode == "remove_linear":
        alpha = np.linspace(0.0, 1.0, len(data))[:, None]
        drift = root_xy_before[-1] - root_xy_before[0]
        data[:, :2] = root_xy_before - alpha * drift
    elif mode == "remove_initial_offset":
        data[:, :2] = root_xy_before - (root_xy_before[0] - first_xy)
    else:
        raise ValueError(f"Unknown xy mode: {mode}")

    if recenter_xy:
        data[:, :2] -= data[0, :2]

    report["root_xy_delta_before"] = (root_xy_before[-1] - root_xy_before[0]).tolist()
    report["root_xy_delta_after"] = (data[-1, :2] - data[0, :2]).tolist()


def apply_ground_constraint(data: np.ndarray, args: argparse.Namespace, report: dict) -> None:
    if args.no_ground_constraint:
        return
    n = min(max(args.ground_reference_frames, 1), len(data))
    ref_root_z = float(np.median(data[:n, 2]))
    min_root_z = ref_root_z + args.root_min_height_delta
    correction = np.maximum(0.0, min_root_z - data[:, 2])
    if args.ground_correction_smooth_window > 1:
        correction = moving_average(correction[:, None], args.ground_correction_smooth_window)[:, 0]
    data[:, 2] += correction
    report["ground_reference_root_z"] = ref_root_z
    report["min_allowed_root_z"] = min_root_z
    report["max_ground_z_correction"] = float(correction.max(initial=0.0))
    report["ground_corrected_frames"] = int(np.count_nonzero(correction > 1.0e-9))


def apply_gravity_prior(data: np.ndarray, args: argparse.Namespace, report: dict) -> None:
    strength = float(args.gravity_prior_strength)
    if strength <= 0.0 or len(data) < 4:
        return
    strength = min(max(strength, 0.0), 1.0)
    dt = 1.0 / float(args.fps)
    z = data[:, 2].copy()
    vel = np.gradient(z, dt)
    acc = np.gradient(vel, dt)

    lower_acc = -float(args.gravity) - float(args.down_acc_margin)
    upper_acc = float(args.max_up_acc)
    acc_clipped = np.clip(acc, lower_acc, upper_acc)

    vel_new = np.empty_like(vel)
    z_new = np.empty_like(z)
    vel_new[0] = vel[0]
    z_new[0] = z[0]
    for i in range(1, len(z)):
        vel_new[i] = vel_new[i - 1] + acc_clipped[i - 1] * dt
        z_new[i] = z_new[i - 1] + vel_new[i - 1] * dt

    # Preserve the original end height to avoid slow vertical drift introduced by integration.
    end_error = z[-1] - z_new[-1]
    z_new += np.linspace(0.0, end_error, len(z_new))
    data[:, 2] = (1.0 - strength) * z + strength * z_new

    report["gravity_prior_strength"] = strength
    report["root_z_acc_before_min_max"] = [float(acc.min()), float(acc.max())]
    report["root_z_acc_after_min_max"] = [float(acc_clipped.min()), float(acc_clipped.max())]


def apply_smoothing(data: np.ndarray, quat_order: Literal["wxyz", "xyzw"], args: argparse.Namespace) -> None:
    if args.smooth_window <= 1:
        return
    data[:, :3] = moving_average(data[:, :3], args.smooth_window)
    if data.shape[1] > 7:
        data[:, 7:] = moving_average(data[:, 7:], args.smooth_window)
    quat = normalize_quat(to_wxyz(data[:, 3:7], quat_order))
    quat = normalize_quat(moving_average(quat, args.smooth_window))
    data[:, 3:7] = from_wxyz(quat, quat_order)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess ELF3 motion CSV data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_file", required=True, type=Path, help="输入 CSV 文件路径。")
    parser.add_argument(
        "--output_file",
        type=Path,
        default=None,
        help="输出 CSV 文件路径；不填时在输入文件名后追加 _clean，例如 shuishou.csv -> shuishou_clean.csv。",
    )
    parser.add_argument("--report_file", type=Path, default=None, help="可选 JSON 报告路径，用来记录删除帧、限位裁剪、地面修正等统计信息。")
    parser.add_argument(
        "--fps",
        type=float,
        # default=200.0,
        default=30.0,
        help="输入 CSV 的帧率，只用于速度、加速度、突变检测；不会自动判断，帧率不对会影响异常帧判断。",
    )
    parser.add_argument(
        "--quat-order",
        choices=("auto", "wxyz", "xyzw"),
        default="auto",
        help="CSV 中 root 四元数列的顺序；auto 会根据 w 分量大小猜测。",
    )
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="ELF3 URDF 路径，用于读取关节上下限。")

    parser.add_argument(
        "--outlier-action",
        choices=("remove", "interpolate", "none"),
        default="remove",
        help="检测到动作突变后的处理方式：remove 删除异常帧，interpolate 插值修复，none 不处理。",
    )
    parser.add_argument("--max-outlier-passes", type=int, default=12, help="异常帧检测/修复最多迭代次数。")
    parser.add_argument("--max-remove-fraction", type=float, default=0.12, help="最多允许删除的帧比例，防止阈值过严删掉大段动作。")
    parser.add_argument("--robust-mult", type=float, default=18.0, help="基于 MAD 的鲁棒阈值倍数；越大越宽松。")
    parser.add_argument("--max-root-xy-step", type=float, default=0.35, help="相邻帧 root XY 最大位移阈值，单位 m。")
    parser.add_argument("--max-root-z-step", type=float, default=0.12, help="相邻帧 root Z 最大高度变化阈值，单位 m。")
    parser.add_argument("--max-joint-step", type=float, default=0.75, help="相邻帧任一关节最大角度变化阈值，单位 rad。")
    parser.add_argument("--max-quat-angle-deg", type=float, default=55.0, help="相邻帧 root 姿态最大旋转角阈值，单位 deg。")
    parser.add_argument("--max-root-xy-speed", type=float, default=6.0, help="root XY 最大速度阈值，单位 m/s。")
    parser.add_argument("--max-root-z-speed", type=float, default=2.5, help="root Z 最大速度阈值，单位 m/s。")
    parser.add_argument("--max-joint-speed", type=float, default=35.0, help="最大关节速度阈值，单位 rad/s。")
    parser.add_argument("--root-xy-step-floor", type=float, default=0.04, help="root XY 位移鲁棒阈值的下限，避免正常小动作被 MAD 阈值压得过低。")
    parser.add_argument("--root-z-step-floor", type=float, default=0.025, help="root Z 位移鲁棒阈值的下限。")
    parser.add_argument("--joint-step-floor", type=float, default=0.10, help="关节角变化鲁棒阈值的下限，单位 rad。")
    parser.add_argument("--quat-angle-floor-deg", type=float, default=12.0, help="root 姿态变化鲁棒阈值的下限，单位 deg。")
    parser.add_argument(
        "--xy-mode",
        choices=("keep", "stationary", "remove_linear", "remove_initial_offset"),
        default="keep",
        help=(
            "root XY 处理方式：keep 保留相对轨迹；stationary 固定在首帧 XY，适合原地舞蹈；"
            "remove_linear 去掉首尾线性漂移；remove_initial_offset 仅保留相对起点的位移。"
        ),
    )
    parser.add_argument(
        "--no-recenter-xy",
        action="store_true",
        help="默认会把输出首帧 XY 平移到原点；打开后保留处理后的绝对 XY 坐标。",
    )

    parser.add_argument("--no-ground-constraint", action="store_true", help="关闭 root 高度地面约束。")
    parser.add_argument("--ground-reference-frames", type=int, default=60, help="用前 N 帧 root 高度中位数作为地面/站立高度参考。")
    parser.add_argument(
        "--root-min-height-delta",
        type=float,
        default=-0.12,
        help="允许的最低 root 高度，相对前 N 帧参考高度的偏移，单位 m；低于该高度会被抬高。",
    )
    parser.add_argument("--ground-correction-smooth-window", type=int, default=5, help="地面高度修正量的平滑窗口，设为 1 表示不平滑。")

    parser.add_argument("--no-joint-limit-clamp", action="store_true", help="关闭基于 URDF 的关节限位裁剪。")
    parser.add_argument("--joint-limit-margin", type=float, default=0.01, help="裁剪关节限位时离上下限保留的安全边距，单位 rad。")

    parser.add_argument("--smooth-window", type=int, default=5, help="root、关节、四元数的移动平均平滑窗口；设为 1 表示不平滑。")
    parser.add_argument("--gravity-prior-strength", type=float, default=0.0, help="root Z 加速度物理先验强度，0 表示关闭，1 表示完全采用修正结果。")
    parser.add_argument("--gravity", type=float, default=9.81, help="重力加速度大小，单位 m/s^2。")
    parser.add_argument("--down-acc-margin", type=float, default=8.0, help="向下加速度允许超过重力的额外余量，单位 m/s^2。")
    parser.add_argument("--max-up-acc", type=float, default=28.0, help="root Z 最大向上加速度阈值，单位 m/s^2。")

    args = parser.parse_args()
    if args.output_file is None:
        args.output_file = default_clean_output_path(args.input_file)

    data, header = load_csv(args.input_file)
    if data.shape[1] != 36:
        print(f"[WARN] Expected ELF3 CSV with 36 columns, got {data.shape[1]}. Continuing anyway.")
    print(f"[INFO] Using input CSV fps: {args.fps:g}")

    report: dict = {
        "input_file": str(args.input_file),
        "output_file": str(args.output_file),
        "fps": args.fps,
        "input_rows": int(len(data)),
        "input_columns": int(data.shape[1]),
        "raw_root_xyz_first": data[0, :3].tolist(),
        "raw_root_xyz_last": data[-1, :3].tolist(),
        "raw_root_xyz_delta": (data[-1, :3] - data[0, :3]).tolist(),
    }

    quat_order = detect_quat_order(data[:, 3:7], args.quat_order)
    report["quat_order"] = quat_order
    quat = normalize_quat(to_wxyz(data[:, 3:7], quat_order))
    data[:, 3:7] = from_wxyz(quat, quat_order)

    data = remove_outlier_frames(data, quat_order, args, report)
    quat = normalize_quat(to_wxyz(data[:, 3:7], quat_order))
    data[:, 3:7] = from_wxyz(quat, quat_order)

    clamp_joint_limits(data, args, report)
    apply_xy_mode(data, args.xy_mode, not args.no_recenter_xy, report)
    apply_ground_constraint(data, args, report)
    apply_gravity_prior(data, args, report)
    apply_smoothing(data, quat_order, args)

    quat = normalize_quat(to_wxyz(data[:, 3:7], quat_order))
    data[:, 3:7] = from_wxyz(quat, quat_order)

    report["output_rows"] = int(len(data))
    report["output_columns"] = int(data.shape[1])
    report["root_xyz_first"] = data[0, :3].tolist()
    report["root_xyz_last"] = data[-1, :3].tolist()
    report["root_xyz_delta"] = (data[-1, :3] - data[0, :3]).tolist()

    save_csv(args.output_file, data, header)

    if args.report_file is not None:
        args.report_file.parent.mkdir(parents=True, exist_ok=True)
        args.report_file.write_text(json.dumps(report, indent=2, sort_keys=True))

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
