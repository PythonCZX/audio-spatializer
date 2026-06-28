"""6-state constant-velocity Kalman filter, RTS smoother, and spline upsampler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from spatializer.vision.depth_proxy import focal_length_px, pinhole_project_to_3d
from spatializer.vision.tracker import Detection


@dataclass
class TrajectorySample:
    """3D kinematic state at time t."""

    t: float
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    r: float
    theta: float
    phi: float
    v_r: float


class KalmanFilter3D:
    """Constant-velocity 6-state Kalman filter [x, y, z, vx, vy, vz]^T with RTS smoother."""

    def __init__(
        self,
        process_accel_std: float = 2.0,
        meas_pos_std: float = 0.05,
    ) -> None:
        self.process_accel_std = float(process_accel_std)
        self.meas_pos_std = float(meas_pos_std)
        self._H = np.zeros((3, 6), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0

    @staticmethod
    def _F(dt: float) -> np.ndarray:
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        return F

    def _Q(self, dt: float) -> np.ndarray:
        q = self.process_accel_std ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = 0.25 * dt4 * q
            Q[i, i + 3] = 0.5 * dt3 * q
            Q[i + 3, i] = 0.5 * dt3 * q
            Q[i + 3, i + 3] = dt2 * q
        return Q

    def smooth(self, times: np.ndarray, positions_xyz: np.ndarray) -> np.ndarray:
        """Run forward Kalman filter and backward RTS smoother on (N, 3) observations."""
        n = len(times)
        if n == 0:
            raise ValueError("Empty observation sequence")
        if n == 1:
            out = np.zeros((1, 6), dtype=np.float64)
            out[0, :3] = positions_xyz[0]
            return out

        dt0 = max(float(times[1] - times[0]), 1e-4)
        v0 = (positions_xyz[1] - positions_xyz[0]) / dt0

        x_filt = np.zeros((n, 6), dtype=np.float64)
        P_filt = np.zeros((n, 6, 6), dtype=np.float64)
        x_pred = np.zeros((n, 6), dtype=np.float64)
        P_pred = np.zeros((n, 6, 6), dtype=np.float64)

        x = np.concatenate([positions_xyz[0], v0]).astype(np.float64)
        P = np.diag([
            self.meas_pos_std ** 2,
            self.meas_pos_std ** 2,
            (2.0 * self.meas_pos_std) ** 2,
            25.0,
            25.0,
            25.0,
        ])
        x_filt[0] = x
        P_filt[0] = P

        I6 = np.eye(6, dtype=np.float64)
        for k in range(1, n):
            dt = max(float(times[k] - times[k - 1]), 1e-4)
            F = self._F(dt)
            Q = self._Q(dt)
            xp = F @ x
            Pp = F @ P @ F.T + Q
            x_pred[k] = xp
            P_pred[k] = Pp

            # Depth measurement uncertainty scales roughly quadratically with distance z
            z_est = max(abs(float(positions_xyz[k, 2])), 0.5)
            r_xy = self.meas_pos_std * (0.5 + 0.1 * z_est)
            r_z = self.meas_pos_std * (0.5 + 0.25 * z_est)
            R = np.diag([r_xy ** 2, r_xy ** 2, r_z ** 2])

            y_res = positions_xyz[k] - self._H @ xp
            S = self._H @ Pp @ self._H.T + R
            K = Pp @ self._H.T @ np.linalg.inv(S)
            x = xp + K @ y_res
            P = (I6 - K @ self._H) @ Pp
            x_filt[k] = x
            P_filt[k] = P

        # Backward Rauch-Tung-Striebel (RTS) smoothing pass
        x_smooth = np.copy(x_filt)
        for k in range(n - 2, -1, -1):
            dt = max(float(times[k + 1] - times[k]), 1e-4)
            F = self._F(dt)
            G = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1])
            x_smooth[k] = x_filt[k] + G @ (x_smooth[k + 1] - x_pred[k + 1])

        return x_smooth


def _state_to_sample(t: float, state: np.ndarray) -> TrajectorySample:
    x, y, z, vx, vy, vz = (float(v) for v in state)
    z_safe = max(z, 0.25)
    r = math.sqrt(x * x + y * y + z_safe * z_safe)
    theta = math.atan2(x, z_safe)
    phi = math.atan2(y, z_safe)
    v_r = (x * vx + y * vy + z_safe * vz) / max(r, 1e-6)
    return TrajectorySample(t=t, x=x, y=y, z=z_safe, vx=vx, vy=vy, vz=vz, r=r, theta=theta, phi=phi, v_r=v_r)


def extract_smooth_trajectory(
    detections: Sequence[Detection],
    fps: float,
    frame_width: int,
    frame_height: int,
    fov_x_deg: float,
    ref_width_m: float,
    process_accel_std: float = 2.0,
    meas_pos_std: float = 0.03,
) -> List[TrajectorySample]:
    """Convert raw 2D detections into Kalman-smoothed 3D kinematic TrajectorySamples."""
    fx = focal_length_px(frame_width, fov_x_deg)
    n = len(detections)
    times = np.array([d.frame_idx / float(fps) for d in detections], dtype=np.float64)
    obs_xyz = np.zeros((n, 3), dtype=np.float64)
    for i, det in enumerate(detections):
        x, y, z, _, _ = pinhole_project_to_3d(
            det.u,
            det.v,
            det.width,
            frame_width,
            frame_height,
            fx,
            ref_width_m,
        )
        obs_xyz[i] = (x, y, z)

    kf = KalmanFilter3D(process_accel_std=process_accel_std, meas_pos_std=meas_pos_std)
    smoothed = kf.smooth(times, obs_xyz)
    return [_state_to_sample(float(times[i]), smoothed[i]) for i in range(n)]


def resample_trajectory_to_blocks(
    trajectory: Sequence[TrajectorySample],
    target_times_s: np.ndarray,
) -> List[TrajectorySample]:
    """Cubic-spline upsample smoothed 3D states from video FPS to arbitrary audio block times."""
    if len(trajectory) == 0:
        raise ValueError("Trajectory cannot be empty")
    if len(trajectory) == 1:
        s0 = trajectory[0]
        return [
            TrajectorySample(
                t=float(t),
                x=s0.x,
                y=s0.y,
                z=s0.z,
                vx=0.0,
                vy=0.0,
                vz=0.0,
                r=s0.r,
                theta=s0.theta,
                phi=s0.phi,
                v_r=0.0,
            )
            for t in target_times_s
        ]

    t_src = np.array([s.t for s in trajectory], dtype=np.float64)
    xyz_src = np.array([[s.x, s.y, s.z] for s in trajectory], dtype=np.float64)

    # Use natural cubic spline inside [t_src[0], t_src[-1]]; linearly extrapolate tail with boundary velocity
    cs_x = CubicSpline(t_src, xyz_src[:, 0], bc_type="natural")
    cs_y = CubicSpline(t_src, xyz_src[:, 1], bc_type="natural")
    cs_z = CubicSpline(t_src, xyz_src[:, 2], bc_type="natural")

    t_min, t_max = float(t_src[0]), float(t_src[-1])
    t_clamped = np.clip(target_times_s, t_min, t_max)

    xs = cs_x(t_clamped)
    ys = cs_y(t_clamped)
    zs = cs_z(t_clamped)
    vxs = cs_x(t_clamped, 1)
    vys = cs_y(t_clamped, 1)
    vzs = cs_z(t_clamped, 1)

    # Linearly extrapolate beyond t_max (e.g. final <1 frame audio tail) using smoothed end velocity
    end_state = trajectory[-1]
    after = target_times_s > t_max
    if np.any(after):
        dt_tail = target_times_s[after] - t_max
        xs[after] = end_state.x + end_state.vx * dt_tail
        ys[after] = end_state.y + end_state.vy * dt_tail
        zs[after] = end_state.z + end_state.vz * dt_tail
        vxs[after] = end_state.vx
        vys[after] = end_state.vy
        vzs[after] = end_state.vz

    out: List[TrajectorySample] = []
    for i, t in enumerate(target_times_s):
        state = np.array([xs[i], ys[i], zs[i], vxs[i], vys[i], vzs[i]], dtype=np.float64)
        out.append(_state_to_sample(float(t), state))
    return out
