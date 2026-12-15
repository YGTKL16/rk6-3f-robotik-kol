"""Two-Stage MuJoCo Sim2Sim RL Environment for RK6-3F Smooth Tracking & Pick-and-Place."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from cad.parameters import ARM_JOINTS, CAM_HUB_JOINT, HOME_ARM_DEG, HOME_GRIP_DEG, get_finger_joints
from control.kinematics import RK6Kinematics
from rl.build_mujoco_model import XML_OUT_PATH, build_mujoco_model
from rl.policy import DEFAULT_EMA_ALPHA, Q_HOME_RAD, Q_MAX_RAD, Q_MIN_RAD, SmoothActionFilter, build_observation

SUBSTEPS = 8  # 8 * (1/240 s) = 1/30 s per RL control step


class RK6MuJoCoEnv:
    """Two-stage MuJoCo RL environment ('reach' or 'pick_place') with jerk penalties & DR."""

    def __init__(
        self,
        task: str = "reach",
        domain_rand: bool = True,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        max_steps: int | None = None,
        xml_path: Path | None = None,
    ) -> None:
        assert task in ("reach", "pick_place"), f"Unknown task: {task}"
        self.task = task
        self.domain_rand = domain_rand
        self.max_steps = max_steps or (150 if task == "reach" else 220)

        mpath = Path(xml_path) if xml_path is not None else XML_OUT_PATH
        if not mpath.exists():
            build_mujoco_model(mpath)
        self.model = mujoco.MjModel.from_xml_path(str(mpath))
        self.data = mujoco.MjData(self.model)

        self.arm_joint_names = [j["name"] for j in ARM_JOINTS]
        self.finger_joint_names = [fj["name"] for fj in get_finger_joints()]
        self.cam_joint_name = CAM_HUB_JOINT["name"]

        self.arm_qpos_adr = [self.model.joint(n).qposadr[0] for n in self.arm_joint_names]
        self.arm_dof_adr = [self.model.joint(n).dofadr[0] for n in self.arm_joint_names]
        self.finger_qpos_adr = [self.model.joint(n).qposadr[0] for n in self.finger_joint_names]
        self.finger_dof_adr = [self.model.joint(n).dofadr[0] for n in self.finger_joint_names]
        self.cam_qpos_adr = self.model.joint(self.cam_joint_name).qposadr[0]

        self.cube_qpos_adr = self.model.joint("cube_red_free").qposadr[0]
        self.cube_dof_adr = self.model.joint("cube_red_free").dofadr[0]
        self.tcp_site_id = self.model.site("tcp_site").id
        self.target_site_id = self.model.site("target_marker").id
        self.goal_site_id = self.model.site("goal_marker").id
        self.cube_body_id = self.model.body("cube_red").id
        self.cube_geom_id = self.model.geom("cube_red_geom").id

        # Base physics values for Domain Randomization resets
        self._base_cube_mass = float(self.model.body_mass[self.cube_body_id])
        self._base_cube_fric = self.model.geom_friction[self.cube_geom_id].copy()
        self._base_gain = self.model.actuator_gainprm.copy()
        self._base_bias = self.model.actuator_biasprm.copy()

        self.filter = SmoothActionFilter(alpha=ema_alpha)
        self._kin = RK6Kinematics()
        self.rng = np.random.default_rng(0)
        self.step_idx = 0
        self.target_pos = np.array([0.173, 0.0, 0.085], dtype=np.float32)
        self.goal_pos = np.array([0.175, 0.085, 0.016], dtype=np.float32)
        self._reach_moving = False
        self._reach_center = np.array([0.165, 0.0, 0.095], dtype=np.float32)
        self._reach_amp = np.array([0.04, 0.075, 0.04], dtype=np.float32)
        self._reach_freq = np.array([0.65, 0.90, 0.75], dtype=np.float32)
        self._reach_phase = np.zeros(3, dtype=np.float32)
        self._renderer: mujoco.Renderer | None = None

    def _apply_domain_randomization(self) -> None:
        self.model.body_mass[self.cube_body_id] = self._base_cube_mass
        self.model.geom_friction[self.cube_geom_id] = self._base_cube_fric
        self.model.actuator_gainprm[:] = self._base_gain
        self.model.actuator_biasprm[:] = self._base_bias
        if not self.domain_rand:
            return
        m_scale = float(self.rng.uniform(0.75, 1.25))
        f_scale = float(self.rng.uniform(0.80, 1.25))
        kp_scale = float(self.rng.uniform(0.85, 1.15))
        self.model.body_mass[self.cube_body_id] = self._base_cube_mass * m_scale
        self.model.geom_friction[self.cube_geom_id, 0] = self._base_cube_fric[0] * f_scale
        # Position actuator uses gainprm[0] = kp and biasprm[1] = -kp, biasprm[2] = -kv
        self.model.actuator_gainprm[:, 0] = self._base_gain[:, 0] * kp_scale
        self.model.actuator_biasprm[:, 1] = self._base_bias[:, 1] * kp_scale

    def _set_home_state(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for i, adr in enumerate(self.arm_qpos_adr):
            self.data.qpos[adr] = float(Q_HOME_RAD[i])
        for adr in self.finger_qpos_adr:
            self.data.qpos[adr] = float(Q_HOME_RAD[6])
        self.data.qpos[self.cam_qpos_adr] = min(math.radians(90.0), float(Q_HOME_RAD[6]) * 2.5)
        self._write_ctrl(Q_HOME_RAD)

    def _write_ctrl(self, q_target_rad: np.ndarray) -> None:
        for i in range(6):
            self.data.ctrl[i] = float(q_target_rad[i])
        g = float(q_target_rad[6])
        self.data.ctrl[6] = min(math.radians(90.0), g * 2.5)
        self.data.ctrl[7] = g
        self.data.ctrl[8] = g
        self.data.ctrl[9] = g

    def _get_q_qd_tcp(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q = np.array(
            [self.data.qpos[a] for a in self.arm_qpos_adr] + [self.data.qpos[self.finger_qpos_adr[0]]],
            dtype=np.float32,
        )
        qd = np.array(
            [self.data.qvel[a] for a in self.arm_dof_adr] + [self.data.qvel[self.finger_dof_adr[0]]],
            dtype=np.float32,
        )
        tcp_pos = self.data.site_xpos[self.tcp_site_id].copy().astype(np.float32)
        tcp_rot = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy().astype(np.float32)
        return q, qd, tcp_pos, tcp_rot

    def _update_reach_target(self, t_sec: float) -> None:
        if self._reach_moving:
            self.target_pos = (
                self._reach_center + self._reach_amp * np.sin(self._reach_freq * t_sec + self._reach_phase)
            ).astype(np.float32)
        self.model.site_pos[self.target_site_id] = self.target_pos

    def _obs(self) -> np.ndarray:
        q, qd, tcp_pos, tcp_rot = self._get_q_qd_tcp()
        if self.task == "reach":
            return build_observation(
                q, qd, self.filter.a_filt, tcp_pos, tcp_rot, self.target_pos, np.zeros(3, dtype=np.float32), 0.0
            )
        cube_pos = self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3].copy().astype(np.float32)
        return build_observation(
            q, qd, self.filter.a_filt, tcp_pos, tcp_rot, cube_pos, self.goal_pos, 1.0
        )

    def reset(
        self,
        seed: int | None = None,
        cube_xy: tuple[float, float] | None = None,
        goal_xy: tuple[float, float] | None = None,
        random_start_pose: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._apply_domain_randomization()
        self._set_home_state()
        q_init = Q_HOME_RAD.copy()
        if random_start_pose:
            cand = Q_HOME_RAD[:6] + self.rng.uniform(
                [-0.35, -0.25, -0.25, -0.30, -0.25, -0.30],
                [0.35, 0.25, 0.25, 0.30, 0.25, 0.30],
            ).astype(np.float32)
            cand = np.clip(cand, Q_MIN_RAD[:6], Q_MAX_RAD[:6])
            if float(self._kin.forward_kinematics(cand)["tcp_pos"][2]) >= 0.055:
                q_init[:6] = cand
                for i, adr in enumerate(self.arm_qpos_adr):
                    self.data.qpos[adr] = float(q_init[i])
                self._write_ctrl(q_init)
        self.step_idx = 0

        if self.task == "reach":
            self._reach_moving = bool(self.rng.random() < 0.55)
            self._reach_phase = self.rng.uniform(0.0, 2.0 * math.pi, size=3).astype(np.float32)
            r_xy = float(self.rng.uniform(0.135, 0.210))
            ang = float(self.rng.uniform(-0.85, 0.85))
            self.target_pos = np.array(
                [r_xy * math.cos(ang), r_xy * math.sin(ang), self.rng.uniform(0.035, 0.135)],
                dtype=np.float32,
            )
            self._update_reach_target(0.0)
            self.model.site_pos[self.goal_site_id] = np.array([0.0, 0.0, -0.5], dtype=np.float32)
            # Park cube safely away under bench during Stage 1 Reach
            self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = np.array([-0.25, 0.25, 0.016])
        else:
            if cube_xy is not None:
                px, py = float(cube_xy[0]), float(cube_xy[1])
            else:
                px = float(self.rng.uniform(0.150, 0.195))
                py = float(self.rng.uniform(-0.100, -0.060))
            if goal_xy is not None:
                gx, gy = float(goal_xy[0]), float(goal_xy[1])
            else:
                gx = float(self.rng.uniform(0.150, 0.195))
                gy = float(self.rng.uniform(0.060, 0.100))
            self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = np.array([px, py, 0.016])
            self.data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.goal_pos = np.array([gx, gy, 0.016], dtype=np.float32)
            self.model.site_pos[self.target_site_id] = np.array([0.0, 0.0, -0.5], dtype=np.float32)
            self.model.site_pos[self.goal_site_id] = self.goal_pos

        mujoco.mj_forward(self.model, self.data)
        self.filter.reset(q_init)
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.step_idx += 1
        if self.task == "reach":
            self._update_reach_target(self.step_idx / 30.0)

        q_target, rate_sq, jerk_sq = self.filter.step(action)
        self._write_ctrl(q_target)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        q, qd, tcp_pos, tcp_rot = self._get_q_qd_tcp()
        down_err = float(np.linalg.norm(tcp_rot[:, 2] - np.array([0.0, 0.0, -1.0])))
        qd_arm_sq = float(np.sum(qd[:6] ** 2))
        smooth_pen = 0.18 * rate_sq + 0.35 * jerk_sq + 0.01 * qd_arm_sq
        table_pen = 4.0 * max(0.0, 0.0155 - float(tcp_pos[2])) / 0.0155

        if self.task == "reach":
            dist = float(np.linalg.norm(self.target_pos - tcp_pos))
            grip_pen = 0.25 * float((q[6] - Q_HOME_RAD[6]) ** 2)
            reward = float(2.2 * math.exp(-14.0 * dist) - 4.0 * dist - 0.8 * down_err - grip_pen - smooth_pen - table_pen)
            info = {"dist_m": dist, "rate_sq": rate_sq, "jerk_sq": jerk_sq, "success": dist < 0.018}
        else:
            cube_pos = self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3].copy().astype(np.float32)
            d_tcp = float(np.linalg.norm(cube_pos - tcp_pos))
            d_goal = float(np.linalg.norm(self.goal_pos[:2] - cube_pos[:2]))
            grasped = (
                (d_tcp < 0.032 and float(q[6]) > math.radians(14.5) and float(self.filter.a_filt[6]) > 0.15 and abs(float(qd[6])) < 0.18)
                or (float(cube_pos[2]) > 0.026 and d_tcp < 0.048)
            )
            lifted = float(np.clip((cube_pos[2] - 0.016) / 0.065, 0.0, 1.0))

            r_reach = 1.5 * math.exp(-12.0 * d_tcp) - 2.0 * d_tcp
            r_grasp = 1.8 if grasped else (0.6 * math.exp(-25.0 * abs(d_tcp - 0.012)) if d_tcp < 0.04 else 0.0)
            r_lift = 3.5 * lifted if (grasped or cube_pos[2] > 0.024) else 0.0
            r_carry = (4.5 * math.exp(-10.0 * d_goal) - 3.0 * d_goal) if (cube_pos[2] > 0.028 or d_goal < 0.04) else 0.0
            at_goal = d_goal < 0.025 and cube_pos[2] < 0.022
            r_place = 5.0 * (1.0 - float(q[6]) / math.radians(36.0)) if at_goal else 0.0
            squeeze_pen = 15.0 * max(0.0, float(q[6]) - math.radians(20.0))
            low_sweep_pen = (
                2.5 * max(0.0, 0.065 - float(tcp_pos[2])) / 0.065
                if (not grasped and math.hypot(float(cube_pos[0]) - float(tcp_pos[0]), float(cube_pos[1]) - float(tcp_pos[1])) > 0.032 and d_goal > 0.035)
                else 0.0
            )

            reward = float(r_reach + r_grasp + r_lift + r_carry + r_place - 0.6 * down_err - smooth_pen - table_pen - squeeze_pen - low_sweep_pen)
            info = {
                "d_tcp_m": d_tcp,
                "d_goal_m": d_goal,
                "cube_z_m": float(cube_pos[2]),
                "rate_sq": rate_sq,
                "jerk_sq": jerk_sq,
                "success": bool(d_goal < 0.032 and cube_pos[2] >= 0.014),
            }

        truncated = self.step_idx >= self.max_steps
        return self._obs(), reward, False, truncated, info

    def render_rgb(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Render RGB frame via MuJoCo CPU/EGL renderer for Colab MP4 videos."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.12, 0.0, 0.11]
        cam.distance = 0.56
        cam.elevation = -28.0
        cam.azimuth = 138.0
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()
