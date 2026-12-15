"""Exact 6-DOF Forward/Inverse Kinematics and cubic trajectory planner for RK6-3F."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from cad.parameters import ARM_JOINTS, HOME_ARM_DEG, TCP_Z_IN_PALM


def _axis_angle_rot(axis: np.ndarray, rad: float) -> np.ndarray:
    ax = axis / np.linalg.norm(axis)
    K = np.array([
        [0.0, -ax[2], ax[1]],
        [ax[2], 0.0, -ax[0]],
        [-ax[1], ax[0], 0.0],
    ])
    return np.eye(3) + math.sin(rad) * K + (1.0 - math.cos(rad)) * (K @ K)


def rotation_error_vec(R_cur: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """Return 3D axis-angle orientation error vector e_rot = R_err_axis * angle (world frame)."""
    R_err = R_target @ R_cur.T
    # Skew-symmetric part gives 0.5 * (R_err - R_err.T) = sin(theta) * [u]_x
    skew = 0.5 * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ])
    tr = float(np.trace(R_err))
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    sin_th = float(np.linalg.norm(skew))
    if sin_th < 1e-8:
        if cos_th > 0.0:
            return skew
        # 180-deg flip: extract eigenvector corresponding to +1
        diag = np.diag(R_err)
        idx = int(np.argmax(diag))
        axis = np.zeros(3)
        axis[idx] = 1.0
        col = R_err[:, idx] + axis
        nrm = float(np.linalg.norm(col))
        return math.pi * (col / nrm if nrm > 1e-8 else axis)
    angle = math.atan2(sin_th, cos_th)
    return (angle / sin_th) * skew


def downward_grasp_rot(yaw_rad: float = 0.0) -> np.ndarray:
    """Return 3x3 rotation matrix with TCP +Z pointing straight down (-Z_world)."""
    # At q = [yaw, 28, 68, 0, 84, 0], R_palm = R_z(yaw) @ R_y(180 deg)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    Ry180 = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    return Rz @ Ry180


class RK6Kinematics:
    """Analytical FK, 6x6 geometric Jacobian, and damped-LS IK solver."""

    def __init__(self) -> None:
        self.joint_names = [j["name"] for j in ARM_JOINTS]
        self.offsets_m = [np.array(j["xyz_mm"], dtype=float) * 0.001 for j in ARM_JOINTS]
        self.axes = [np.array(j["axis"], dtype=float) for j in ARM_JOINTS]
        self.limits_rad = np.array([[math.radians(j["limit_deg"][0]), math.radians(j["limit_deg"][1])] for j in ARM_JOINTS])
        self.limits_deg = np.array([j["limit_deg"] for j in ARM_JOINTS], dtype=float)
        self.home_rad = np.radians(HOME_ARM_DEG)
        self.tcp_offset_m = np.array([0.0, 0.0, TCP_Z_IN_PALM * 0.001], dtype=float)

    def clamp_rad(self, q_rad: np.ndarray) -> np.ndarray:
        return np.clip(q_rad, self.limits_rad[:, 0], self.limits_rad[:, 1])

    def clamp_deg(self, q_deg: Sequence[float]) -> np.ndarray:
        return np.clip(np.asarray(q_deg, dtype=float), self.limits_deg[:, 0], self.limits_deg[:, 1])

    def forward_kinematics(self, q_rad: Sequence[float]) -> dict[str, object]:
        """Compute link transforms and TCP world pose (SI meters)."""
        q = np.asarray(q_rad, dtype=float)
        assert q.shape == (6,)
        T = np.eye(4)
        link_transforms: dict[str, np.ndarray] = {"base_link": T.copy()}
        joint_origins: list[np.ndarray] = []
        joint_axes_world: list[np.ndarray] = []

        for i, j in enumerate(ARM_JOINTS):
            T_off = np.eye(4)
            T_off[:3, 3] = self.offsets_m[i]
            T = T @ T_off
            joint_origins.append(T[:3, 3].copy())
            joint_axes_world.append((T[:3, :3] @ self.axes[i]).copy())

            T_rot = np.eye(4)
            T_rot[:3, :3] = _axis_angle_rot(self.axes[i], float(q[i]))
            T = T @ T_rot
            link_transforms[j["child"]] = T.copy()

        T_tcp = np.eye(4)
        T_tcp[:3, 3] = self.tcp_offset_m
        T_world_tcp = T @ T_tcp
        return {
            "links": link_transforms,
            "tcp_transform": T_world_tcp,
            "tcp_pos": T_world_tcp[:3, 3].copy(),
            "tcp_rot": T_world_tcp[:3, :3].copy(),
            "joint_origins": joint_origins,
            "joint_axes": joint_axes_world,
        }

    def forward_kinematics_deg(self, q_deg: Sequence[float]) -> dict[str, object]:
        return self.forward_kinematics(np.radians(q_deg))

    def jacobian(self, q_rad: Sequence[float]) -> np.ndarray:
        """Compute 6x6 geometric Jacobian [linear_vel; angular_vel] at TCP."""
        fk = self.forward_kinematics(q_rad)
        p_tcp = fk["tcp_pos"]
        origins = fk["joint_origins"]
        axes = fk["joint_axes"]
        J = np.zeros((6, 6), dtype=float)
        for i in range(6):
            z_i = axes[i]
            p_i = origins[i]
            J[:3, i] = np.cross(z_i, p_tcp - p_i)
            J[3:, i] = z_i
        return J

    def inverse_kinematics(
        self,
        target_pos: Sequence[float],
        target_rot: np.ndarray | None = None,
        q_init_rad: Sequence[float] | None = None,
        max_iters: int = 200,
        pos_tol: float = 2e-4,
        rot_tol: float = 4e-3,
        damping: float = 0.02,
    ) -> tuple[np.ndarray, bool, float, float]:
        """Solve damped-least-squares IK with joint limit clamping and multi-seed fallback."""
        p_des = np.asarray(target_pos, dtype=float)
        yaw_guess = math.atan2(p_des[1], p_des[0]) if (abs(p_des[0]) + abs(p_des[1])) > 1e-4 else 0.0

        seeds: list[np.ndarray] = []
        if q_init_rad is not None:
            seeds.append(self.clamp_rad(np.asarray(q_init_rad, dtype=float)))
        seeds.append(self.clamp_rad(np.array([yaw_guess, math.radians(28), math.radians(68), 0.0, math.radians(84), 0.0])))
        seeds.append(self.clamp_rad(np.array([yaw_guess, math.radians(45), math.radians(55), 0.0, math.radians(80), 0.0])))
        seeds.append(self.clamp_rad(np.array([yaw_guess, math.radians(15), math.radians(80), 0.0, math.radians(85), 0.0])))
        seeds.append(self.home_rad.copy())

        best_q = seeds[0].copy()
        best_score = float("inf")
        best_pe = float("inf")
        best_re = float("inf")

        for seed in seeds:
            q = seed.copy()
            for _ in range(max_iters):
                fk = self.forward_kinematics(q)
                e_p = p_des - fk["tcp_pos"]
                pe = float(np.linalg.norm(e_p))
                if target_rot is not None:
                    e_r = rotation_error_vec(fk["tcp_rot"], target_rot)
                    re = float(np.linalg.norm(e_r))
                else:
                    e_r = np.zeros(3)
                    re = 0.0

                if pe < pos_tol and (target_rot is None or re < rot_tol):
                    return q, True, pe, re

                J = self.jacobian(q)
                if target_rot is None:
                    J_eff = J[:3, :]
                    err = e_p
                    lam = damping
                    dq = J_eff.T @ np.linalg.solve(J_eff @ J_eff.T + (lam**2) * np.eye(3), err)
                else:
                    # Weight position 1.0 m -> rad scale (~3x weight on position for mm precision)
                    W = np.diag([4.0, 4.0, 4.0, 1.0, 1.0, 1.0])
                    Jw = W @ J
                    err = W @ np.concatenate([e_p, e_r])
                    lam = damping
                    dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + (lam**2) * np.eye(6), err)

                step_norm = float(np.max(np.abs(dq)))
                if step_norm > 0.25:
                    dq = dq * (0.25 / step_norm)
                q = self.clamp_rad(q + dq)

            fk = self.forward_kinematics(q)
            pe = float(np.linalg.norm(p_des - fk["tcp_pos"]))
            re = float(np.linalg.norm(rotation_error_vec(fk["tcp_rot"], target_rot))) if target_rot is not None else 0.0
            score = pe * 100.0 + re
            if score < best_score:
                best_score = score
                best_q = q.copy()
                best_pe = pe
                best_re = re
            if best_pe < pos_tol and (target_rot is None or best_re < rot_tol):
                return best_q, True, best_pe, best_re

        ok = best_pe < 2e-3 and (target_rot is None or best_re < 0.02)
        return best_q, ok, best_pe, best_re

    def inverse_kinematics_deg(
        self,
        target_pos: Sequence[float],
        target_rot: np.ndarray | None = None,
        q_init_deg: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, bool, float, float]:
        q_init_rad = np.radians(q_init_deg) if q_init_deg is not None else None
        q_rad, ok, pe, re = self.inverse_kinematics(target_pos, target_rot=target_rot, q_init_rad=q_init_rad)
        return np.degrees(q_rad), ok, pe, re


def plan_cubic_trajectory(
    q_start: Sequence[float],
    q_end: Sequence[float],
    duration_s: float,
    hz: float = 60.0,
) -> np.ndarray:
    """Return C1 cubic joint-space trajectory (N, D) with zero start/end velocity."""
    q0 = np.asarray(q_start, dtype=float)
    q1 = np.asarray(q_end, dtype=float)
    steps = max(2, int(round(duration_s * hz)))
    s = np.linspace(0.0, 1.0, steps)
    h = 3.0 * (s**2) - 2.0 * (s**3)
    return q0[None, :] + h[:, None] * (q1 - q0)[None, :]


def plan_quintic_trajectory(
    q_start: Sequence[float],
    q_end: Sequence[float],
    duration_s: float,
    hz: float = 60.0,
) -> np.ndarray:
    """Return C2 minimum-jerk 5th-order polynomial trajectory (N, D)."""
    q0 = np.asarray(q_start, dtype=float)
    q1 = np.asarray(q_end, dtype=float)
    steps = max(2, int(round(duration_s * hz)))
    tau = np.linspace(0.0, 1.0, steps)
    s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
    return q0[None, :] + s[:, None] * (q1 - q0)[None, :]
