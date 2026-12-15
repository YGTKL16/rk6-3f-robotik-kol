"""Fast NumPy kinematic + compliant-grasp RL environment & minimum-jerk teacher."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cad.parameters import HOME_ARM_DEG
from control.kinematics import RK6Kinematics, downward_grasp_rot, plan_quintic_trajectory
from rl.policy import (
    DEFAULT_EMA_ALPHA,
    DT_CTRL,
    MAX_RATE_RAD,
    Q_HOME_RAD,
    Q_MAX_RAD,
    Q_MIN_RAD,
    SmoothActionFilter,
    build_observation,
)


class RK6KinematicEnv:
    """Fast pure-NumPy kinematic twin of RK6MuJoCoEnv for BC warm-start & local PPO smoke tests."""

    def __init__(
        self,
        task: str = "reach",
        domain_rand: bool = True,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        max_steps: int | None = None,
    ) -> None:
        assert task in ("reach", "pick_place")
        self.task = task
        self.domain_rand = domain_rand
        self.max_steps = max_steps or (150 if task == "reach" else 220)

        self.kin = RK6Kinematics()
        self.filter = SmoothActionFilter(alpha=ema_alpha)
        self.rng = np.random.default_rng(0)

        self.q = Q_HOME_RAD.copy()
        self.qd = np.zeros(7, dtype=np.float32)
        self.step_idx = 0

        self.target_pos = np.array([0.173, 0.0, 0.085], dtype=np.float32)
        self.cube_pos = np.array([0.175, -0.085, 0.016], dtype=np.float32)
        self.goal_pos = np.array([0.175, 0.085, 0.016], dtype=np.float32)
        self._grasped = False
        self._reach_moving = False
        self._reach_center = np.array([0.165, 0.0, 0.095], dtype=np.float32)
        self._reach_amp = np.array([0.04, 0.075, 0.04], dtype=np.float32)
        self._reach_freq = np.array([0.65, 0.90, 0.75], dtype=np.float32)
        self._reach_phase = np.zeros(3, dtype=np.float32)

    def _obs(self) -> np.ndarray:
        fk = self.kin.forward_kinematics(self.q[:6])
        if self.task == "reach":
            return build_observation(
                self.q,
                self.qd,
                self.filter.a_filt,
                fk["tcp_pos"],
                fk["tcp_rot"],
                self.target_pos,
                np.zeros(3, dtype=np.float32),
                0.0,
            )
        return build_observation(
            self.q,
            self.qd,
            self.filter.a_filt,
            fk["tcp_pos"],
            fk["tcp_rot"],
            self.cube_pos,
            self.goal_pos,
            1.0,
        )

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.q = Q_HOME_RAD.copy()
        self.qd.fill(0.0)
        self.step_idx = 0
        self._grasped = False
        self.filter.reset(self.q)

        if self.task == "reach":
            self._reach_moving = bool(self.rng.random() < 0.55)
            self._reach_phase = self.rng.uniform(0.0, 2.0 * math.pi, size=3).astype(np.float32)
            if self._reach_moving:
                self.target_pos = (
                    self._reach_center + self._reach_amp * np.sin(self._reach_phase)
                ).astype(np.float32)
            else:
                r_xy = float(self.rng.uniform(0.135, 0.210))
                ang = float(self.rng.uniform(-0.85, 0.85))
                self.target_pos = np.array(
                    [r_xy * math.cos(ang), r_xy * math.sin(ang), self.rng.uniform(0.035, 0.135)],
                    dtype=np.float32,
                )
        else:
            px = float(self.rng.uniform(0.145, 0.205))
            py = float(self.rng.uniform(-0.115, -0.055))
            gx = float(self.rng.uniform(0.145, 0.205))
            gy = float(self.rng.uniform(0.055, 0.115))
            self.cube_pos = np.array([px, py, 0.016], dtype=np.float32)
            self.goal_pos = np.array([gx, gy, 0.016], dtype=np.float32)

        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.step_idx += 1
        if self.task == "reach" and self._reach_moving:
            t_sec = self.step_idx / 30.0
            self.target_pos = (
                self._reach_center + self._reach_amp * np.sin(self._reach_freq * t_sec + self._reach_phase)
            ).astype(np.float32)

        q_target, rate_sq, jerk_sq = self.filter.step(action)
        q_prev = self.q.copy()
        # 2nd-order servo lag surrogate matching 30 Hz PD response
        self.q = np.clip(self.q + 0.62 * (q_target - self.q), Q_MIN_RAD, Q_MAX_RAD)
        self.qd = (self.q - q_prev) / DT_CTRL

        fk = self.kin.forward_kinematics(self.q[:6])
        tcp_pos = fk["tcp_pos"].astype(np.float32)
        tcp_rot = fk["tcp_rot"].astype(np.float32)
        down_err = float(np.linalg.norm(tcp_rot[:, 2] - np.array([0.0, 0.0, -1.0])))
        qd_arm_sq = float(np.sum(self.qd[:6] ** 2))
        smooth_pen = 0.18 * rate_sq + 0.35 * jerk_sq + 0.01 * qd_arm_sq
        table_pen = 4.0 * max(0.0, 0.0155 - float(tcp_pos[2])) / 0.0155

        if self.task == "reach":
            dist = float(np.linalg.norm(self.target_pos - tcp_pos))
            grip_pen = 0.25 * float((self.q[6] - Q_HOME_RAD[6]) ** 2)
            reward = float(2.2 * math.exp(-14.0 * dist) - 4.0 * dist - 0.8 * down_err - grip_pen - smooth_pen - table_pen)
            info = {"dist_m": dist, "rate_sq": rate_sq, "jerk_sq": jerk_sq, "success": dist < 0.018}
        else:
            d_tcp = float(np.linalg.norm(self.cube_pos - tcp_pos))
            if not self._grasped and d_tcp < 0.025 and float(self.q[6]) > math.radians(16.0):
                self._grasped = True
            elif self._grasped and float(self.q[6]) < math.radians(12.0):
                self._grasped = False

            if self._grasped:
                self.cube_pos = tcp_pos.copy()
                if self.cube_pos[2] < 0.016:
                    self.cube_pos[2] = 0.016
            elif self.cube_pos[2] > 0.016:
                self.cube_pos[2] = max(0.016, float(self.cube_pos[2]) - 0.012)

            d_tcp = float(np.linalg.norm(self.cube_pos - tcp_pos))
            d_goal = float(np.linalg.norm(self.goal_pos[:2] - self.cube_pos[:2]))
            lifted = float(np.clip((float(self.cube_pos[2]) - 0.016) / 0.065, 0.0, 1.0))

            r_reach = 1.5 * math.exp(-12.0 * d_tcp) - 2.0 * d_tcp
            r_grasp = 1.8 if self._grasped else (0.6 * math.exp(-25.0 * abs(d_tcp - 0.012)) if d_tcp < 0.04 else 0.0)
            r_lift = 3.5 * lifted if (self._grasped or float(self.cube_pos[2]) > 0.024) else 0.0
            r_carry = (4.5 * math.exp(-10.0 * d_goal) - 3.0 * d_goal) if (float(self.cube_pos[2]) > 0.028 or d_goal < 0.04) else 0.0
            at_goal = d_goal < 0.025 and float(self.cube_pos[2]) < 0.022
            r_place = 5.0 * (1.0 - float(self.q[6]) / math.radians(36.0)) if at_goal else 0.0

            reward = float(r_reach + r_grasp + r_lift + r_carry + r_place - 0.6 * down_err - smooth_pen - table_pen)
            info = {
                "d_tcp_m": d_tcp,
                "d_goal_m": d_goal,
                "cube_z_m": float(self.cube_pos[2]),
                "rate_sq": rate_sq,
                "jerk_sq": jerk_sq,
                "success": bool(d_goal < 0.032 and float(self.cube_pos[2]) >= 0.014),
            }

        truncated = self.step_idx >= self.max_steps
        return self._obs(), reward, False, truncated, info


def _fast_warm_ik(
    kin: RK6Kinematics,
    target_pos: np.ndarray,
    yaw: float,
    q_seed: np.ndarray,
    max_iters: int = 18,
) -> np.ndarray:
    """Fast single-seed warm-started damped-LS IK (~0.2 ms/step for continuous tracking)."""
    q = kin.clamp_rad(q_seed.copy())
    R_des = downward_grasp_rot(yaw)
    W = np.diag([4.0, 4.0, 4.0, 1.0, 1.0, 1.0])
    from control.kinematics import rotation_error_vec

    for _ in range(max_iters):
        fk = kin.forward_kinematics(q)
        e_p = target_pos - fk["tcp_pos"]
        e_r = rotation_error_vec(fk["tcp_rot"], R_des)
        if float(np.linalg.norm(e_p)) < 4e-4 and float(np.linalg.norm(e_r)) < 8e-3:
            break
        J = W @ kin.jacobian(q)
        err = W @ np.concatenate([e_p, e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(6), err)
        mx = float(np.max(np.abs(dq)))
        if mx > 0.20:
            dq = dq * (0.20 / mx)
        q = kin.clamp_rad(q + dq)
    return q


def _teacher_action(q_now: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    """Compute smooth [-1, 1] rate action steering SmoothActionFilter toward q_des."""
    tau_track = 0.12
    raw = (q_des - q_now) / (tau_track * MAX_RATE_RAD)
    return np.clip(raw, -1.0, 1.0).astype(np.float32)


def markov_reach_action(
    kin: RK6Kinematics,
    q_now: np.ndarray,
    target_pos: np.ndarray,
    q_ik_seed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-loop Markovian Reach expert returning (action_7, q_ik_seed_next)."""
    seed = np.asarray(q_now[:6] if q_ik_seed is None else q_ik_seed, dtype=np.float64)
    yaw = math.atan2(float(target_pos[1]), float(target_pos[0])) if (abs(float(target_pos[0])) + abs(float(target_pos[1])) > 1e-4) else 0.0
    q_ik = _fast_warm_ik(kin, np.asarray(target_pos, dtype=np.float64), yaw, seed, max_iters=18)
    arm_act = (q_ik - q_now[:6]) / (0.12 * MAX_RATE_RAD[:6])
    grip_act = (float(Q_HOME_RAD[6]) - float(q_now[6])) / (0.12 * float(MAX_RATE_RAD[6]))
    act = np.clip(np.concatenate([arm_act, [grip_act]]), -1.0, 1.0).astype(np.float32)
    return act, q_ik


def markov_pick_place_action(
    kin: RK6Kinematics,
    q_now: np.ndarray,
    qd_now: np.ndarray,
    prev_act: np.ndarray,
    tcp_pos: np.ndarray,
    cube_pos: np.ndarray,
    goal_pos: np.ndarray,
) -> np.ndarray:
    """Closed-loop pure-obs Markovian top-down Pick-and-Place expert (10/10 MuJoCo verified)."""
    APP_Z = 0.088
    GRASP_Z = 0.0175
    CARRY_Z = 0.095
    PLACE_Z = 0.0195
    OPEN_DEG = 2.0

    grip_deg = math.degrees(float(q_now[6]))
    d_xy_cube = math.hypot(float(tcp_pos[0]) - float(cube_pos[0]), float(tcp_pos[1]) - float(cube_pos[1]))
    d_tcp = float(np.linalg.norm(tcp_pos - cube_pos))
    d_goal_xy = math.hypot(float(cube_pos[0]) - float(goal_pos[0]), float(cube_pos[1]) - float(goal_pos[1]))
    holding = (
        (d_tcp < 0.032 and grip_deg >= 14.5 and float(prev_act[6]) > 0.15 and abs(float(qd_now[6])) < 0.18)
        or (float(cube_pos[2]) > 0.026 and d_tcp < 0.048)
    )

    close_grip = False
    speed_cap = 0.85

    if d_goal_xy < 0.024 and float(cube_pos[2]) < 0.025:
        if grip_deg > 4.5:
            des_xyz = np.array([float(goal_pos[0]), float(goal_pos[1]), PLACE_Z + 0.002], dtype=np.float64)
            speed_cap = 0.35
        else:
            des_xyz = np.array([float(goal_pos[0]), float(goal_pos[1]), APP_Z], dtype=np.float64)
            speed_cap = 0.70
    elif holding:
        close_grip = True
        speed_cap = 0.48
        if d_goal_xy <= 0.020:
            des_xyz = np.array([float(goal_pos[0]), float(goal_pos[1]), PLACE_Z], dtype=np.float64)
            speed_cap = 0.38
        elif float(cube_pos[2]) < 0.075 and d_goal_xy > 0.030:
            des_xyz = np.array([float(cube_pos[0]), float(cube_pos[1]), CARRY_Z], dtype=np.float64)
            speed_cap = 0.48
        else:
            des_xyz = np.array([float(goal_pos[0]), float(goal_pos[1]), CARRY_Z], dtype=np.float64)
    elif d_xy_cube < 0.015 and float(tcp_pos[2]) < 0.025 and float(cube_pos[2]) < 0.025:
        close_grip = True
        des_xyz = np.array([float(cube_pos[0]), float(cube_pos[1]), GRASP_Z], dtype=np.float64)
        speed_cap = 0.20
    elif d_xy_cube < 0.020 and float(tcp_pos[2]) >= 0.025:
        des_xyz = np.array([float(cube_pos[0]), float(cube_pos[1]), GRASP_Z], dtype=np.float64)
        speed_cap = 0.55
    else:
        if float(tcp_pos[2]) < 0.068 and d_xy_cube > 0.035:
            des_xyz = np.array([float(tcp_pos[0]), float(tcp_pos[1]), APP_Z], dtype=np.float64)
            speed_cap = 0.75
        else:
            des_xyz = np.array([float(cube_pos[0]), float(cube_pos[1]), APP_Z], dtype=np.float64)
            speed_cap = 0.75

    yaw = math.atan2(float(des_xyz[1]), float(des_xyz[0])) if (abs(float(des_xyz[0])) + abs(float(des_xyz[1])) > 1e-4) else 0.0
    q_ik = _fast_warm_ik(kin, des_xyz, yaw, np.asarray(q_now[:6], dtype=np.float64), max_iters=35)
    dq = q_ik - q_now[:6]
    raw_arm = dq / (0.16 * MAX_RATE_RAD[:6])
    peak = float(np.max(np.abs(raw_arm)))
    if peak > speed_cap:
        raw_arm = raw_arm * (speed_cap / peak)
    if close_grip:
        grip_act = 0.75 if (not holding or grip_deg < 19.2) else 0.35
    else:
        grip_act = (math.radians(OPEN_DEG) - float(q_now[6])) / (0.09 * float(MAX_RATE_RAD[6]))
    return np.clip(np.concatenate([raw_arm, [grip_act]]), -1.0, 1.0).astype(np.float32)


def generate_teacher_dataset(
    num_demos: int = 160,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate minimum-jerk (Stage 1 Reach + Stage 2 Pick-and-Place) (obs, action) pairs."""
    rng = np.random.default_rng(seed)
    kin = RK6Kinematics()
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []

    n_reach = num_demos // 2
    # --- Stage 1 Teacher Rollouts (Static + Moving Smooth 3D Targets) ---
    env_r = RK6KinematicEnv(task="reach", domain_rand=False, max_steps=130)
    for ep in range(n_reach):
        obs, _ = env_r.reset(seed=int(rng.integers(0, 1_000_000)))
        q_seed = Q_HOME_RAD[:6].copy()
        for t in range(110):
            tp = env_r.target_pos
            yaw = math.atan2(float(tp[1]), float(tp[0]))
            q_ik = _fast_warm_ik(kin, tp, yaw, q_seed, max_iters=16 if t > 0 else 40)
            q_seed = q_ik
            q_des = np.concatenate([q_ik, [Q_HOME_RAD[6]]]).astype(np.float32)
            act = _teacher_action(env_r.q, q_des)
            obs_list.append(obs)
            act_list.append(act)
            if ep % 3 == 0:
                act_step = np.clip(act + rng.normal(0.0, 0.03, size=7).astype(np.float32), -1.0, 1.0)
            else:
                act_step = act
            obs, _, _, _, _ = env_r.step(act_step)

    # --- Stage 2 Teacher Rollouts (Randomized Pick-and-Place Quintic Segments) ---
    env_p = RK6KinematicEnv(task="pick_place", domain_rand=False, max_steps=210)
    open_rad = math.radians(2.0)
    grasp_rad = math.radians(19.5)
    home_rad = np.radians(HOME_ARM_DEG)

    for ep in range(num_demos - n_reach):
        obs, _ = env_p.reset(seed=int(rng.integers(0, 1_000_000)))
        px, py, _ = env_p.cube_pos.tolist()
        gx, gy, _ = env_p.goal_pos.tolist()
        app_z = 0.085
        grasp_z = 0.0175
        carry_z = 0.098

        def _ik(xyz, seed_q):
            yw = math.atan2(xyz[1], xyz[0])
            q_s, _, _, _ = kin.inverse_kinematics(xyz, target_rot=downward_grasp_rot(yw), q_init_rad=seed_q)
            return q_s

        q_p_app = _ik((px, py, app_z), home_rad)
        q_p = _ik((px, py, grasp_z), q_p_app)
        q_l = _ik((px, py, carry_z), q_p)
        q_g_app = _ik((gx, gy, carry_z), q_l)
        q_g = _ik((gx, gy, grasp_z + 0.002), q_g_app)
        q_ret = _ik((gx, gy, app_z), q_g)

        segs = [
            (home_rad, q_p_app, Q_HOME_RAD[6], open_rad, 0.9),
            (q_p_app, q_p, open_rad, open_rad, 0.7),
            (q_p, q_p, open_rad, grasp_rad, 0.8),
            (q_p, q_l, grasp_rad, grasp_rad, 0.8),
            (q_l, q_g_app, grasp_rad, grasp_rad, 1.3),
            (q_g_app, q_g, grasp_rad, grasp_rad, 0.7),
            (q_g, q_g, grasp_rad, open_rad, 0.5),
            (q_g, q_ret, open_rad, open_rad, 0.6),
        ]
        traj_7 = []
        for q0, q1, g0, g1, dur in segs:
            arm_seg = plan_quintic_trajectory(q0, q1, dur, hz=30.0)
            grip_seg = plan_quintic_trajectory([g0], [g1], dur, hz=30.0)[:, 0]
            traj_7.append(np.column_stack([arm_seg, grip_seg]))
        full_traj = np.vstack(traj_7).astype(np.float32)

        for idx_step in range(len(full_traj)):
            look_idx = min(idx_step + 2, len(full_traj) - 1)
            q_des = full_traj[look_idx]
            act = _teacher_action(env_p.q, q_des)
            obs_list.append(obs)
            act_list.append(act)
            if ep % 3 == 0:
                act_step = np.clip(act + rng.normal(0.0, 0.025, size=7).astype(np.float32), -1.0, 1.0)
            else:
                act_step = act
            obs, _, _, _, _ = env_p.step(act_step)

    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)
