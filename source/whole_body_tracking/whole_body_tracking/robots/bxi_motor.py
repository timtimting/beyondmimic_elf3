"""BXI motor torque-speed data for ELF3."""

from __future__ import annotations

import numpy as np

BXI_50_TN_POINTS = [
    [0.0, 25.0],
    [1.57, 25.0],
    [3.43, 25.2],
    [5.29, 24.8],
    [7.16, 23.5],
    [9.02, 20.8],
    [10.88, 17.2],
    [12.74, 13.5],
    [14.60, 9.8],
    [16.46, 6.2],
    [18.33, 3.1],
]

BXI_70_TN_POINTS = [
    [0.0, 50.0],
    [0.84, 48.4],
    [2.78, 47.3],
    [4.72, 45.6],
    [6.67, 42.8],
    [8.61, 37.8],
    [10.55, 30.6],
    [12.50, 22.1],
    [14.44, 14.5],
    [16.38, 8.1],
    [18.33, 3.5],
]

BXI_85_TN_POINTS = [
    [0.0, 150.0],
    [1.05, 96.0],
    [3.08, 96.0],
    [5.12, 96.0],
    [7.16, 96.0],
    [9.19, 94.8],
    [11.23, 90.9],
    [13.26, 62.5],
    [15.30, 32.2],
    [17.34, 12.4],
    [19.37, 8.0],
]

JOINT_MOTOR_MAP = {
    "wrist_x": "BXI-50",
    "wrist_y": "BXI-50",
    "wrist_z": "BXI-50",
    "shoulder_z": "BXI-50",
    "ankle_x": "BXI-50x2",
    "ankle_y": "BXI-50x2",
    "hip_z": "BXI-70",
    "waist_x": "BXI-70",
    "waist_y": "BXI-70",
    "shoulder_x": "BXI-70",
    "shoulder_y": "BXI-70",
    "elbow_y": "BXI-70",
    "hip_x": "BXI-85",
    "hip_y": "BXI-85",
    "waist_z": "BXI-85",
    "knee_y": "BXI-85",
}


def scale_tn_points(tn_points: list[list[float]], factor: float) -> list[list[float]]:
    """Scale torque values in a torque-speed curve."""

    return [[speed, torque * factor] for speed, torque in tn_points]


class BXIMotor:
    """BXI motor model with piecewise-linear torque-speed interpolation."""

    def __init__(self, name: str, tn_points: list[list[float]]):
        self.name = name
        points = np.asarray(tn_points, dtype=np.float64)
        self._speeds = points[:, 0]
        self._torques = points[:, 1]
        self.peak_torque = float(self._torques.max())

        slope = (self._torques[-1] - self._torques[-2]) / (self._speeds[-1] - self._speeds[-2])
        if slope < 0.0:
            self.max_velocity = float(self._speeds[-1] - self._torques[-1] / slope)
        else:
            self.max_velocity = float(self._speeds[-1])

        self._ext_speeds = np.concatenate([[0.0], self._speeds, [self.max_velocity]])
        self._ext_torques = np.concatenate([[self.peak_torque], self._torques, [0.0]])

    def max_torque_at_speed(self, speed: float) -> float:
        torque = float(np.interp(abs(speed), self._ext_speeds, self._ext_torques))
        return max(torque, 0.0)

    def is_within_curve(self, speed: float, torque: float) -> bool:
        return abs(torque) <= self.max_torque_at_speed(speed)

    def __repr__(self) -> str:
        return (
            f"BXIMotor({self.name!r}, "
            f"peak_torque={self.peak_torque:.1f} Nm, "
            f"max_velocity={self.max_velocity:.1f} rad/s)"
        )


BXI_50 = BXIMotor("BXI-50", BXI_50_TN_POINTS)
BXI_70 = BXIMotor("BXI-70", BXI_70_TN_POINTS)
BXI_85 = BXIMotor("BXI-85", BXI_85_TN_POINTS)
BXI_50x2 = BXIMotor("BXI-50x2", scale_tn_points(BXI_50_TN_POINTS, 2.0))

MOTORS = {
    "BXI-50": BXI_50,
    "BXI-70": BXI_70,
    "BXI-85": BXI_85,
    "BXI-50x2": BXI_50x2,
}


def get_motor(joint_name: str) -> BXIMotor:
    """Look up the BXI motor model for a joint name."""

    for key, motor_name in JOINT_MOTOR_MAP.items():
        if key in joint_name:
            return MOTORS[motor_name]
    raise ValueError(f"No motor mapping found for: {joint_name}")


def build_tn_table(joint_names: list[str], device: str = "cuda:0"):
    """Build GPU lookup tensors for a list of joint names."""

    import torch

    raw_curves: list[tuple[np.ndarray, np.ndarray, float]] = []
    for joint_name in joint_names:
        motor = get_motor(joint_name)
        raw_curves.append((motor._ext_speeds, motor._ext_torques, motor.peak_torque))

    max_points = max(len(speeds) for speeds, _, _ in raw_curves)
    speeds_np = np.zeros((len(joint_names), max_points), dtype=np.float32)
    torques_np = np.zeros((len(joint_names), max_points), dtype=np.float32)
    peaks_np = np.zeros(len(joint_names), dtype=np.float32)

    for index, (speeds, torques, peak_torque) in enumerate(raw_curves):
        num_points = len(speeds)
        speeds_np[index, :num_points] = speeds
        torques_np[index, :num_points] = torques
        peaks_np[index] = peak_torque
        speeds_np[index, num_points:] = speeds[-1]

    tn_speeds = torch.tensor(speeds_np, device=device, dtype=torch.float32)
    tn_torques = torch.tensor(torques_np, device=device, dtype=torch.float32)
    tn_peaks = torch.tensor(peaks_np, device=device, dtype=torch.float32)
    return tn_speeds, tn_torques, tn_peaks


def tn_max_torque_gpu(speeds_abs, tn_speeds, tn_torques):
    """Vectorized piecewise-linear T-N lookup."""

    import torch

    num_envs, _ = speeds_abs.shape
    num_points = tn_speeds.shape[1]

    bp_s = tn_speeds.unsqueeze(0).expand(num_envs, -1, -1).contiguous()
    bp_t = tn_torques.unsqueeze(0).expand(num_envs, -1, -1)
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
