"""Shared Pick-and-Place trajectory state machine for Isaac Sim & standalone UE5."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cad.parameters import HOME_ARM_DEG, HOME_GRIP_DEG, WORKBENCH_PROPS
from control.kinematics import RK6Kinematics, downward_grasp_rot, plan_quintic_trajectory


@dataclass
class PickPlaceStep:
    arm_deg: np.ndarray
    grip_deg: float
    phase: str
    target_prop: str


class PickAndPlaceStateMachine:
    """Generates smooth multi-object Pick-and-Place trajectories in joint space."""

    def __init__(self, hz: float = 60.0, loop: bool = True) -> None:
        self.hz = hz
        self.loop = loop
        self.kin = RK6Kinematics()
        self.props = WORKBENCH_PROPS
        self.prop_idx = 0
        self._queue: list[PickPlaceStep] = []
        self._cursor = 0
        self.completed_cycles = 0
        self._build_cycle_for_prop(0)

    def reset(self, prop_idx: int = 0) -> None:
        self.prop_idx = prop_idx % len(self.props)
        self.completed_cycles = 0
        self._build_cycle_for_prop(self.prop_idx)

    def _solve_pose(self, pos_m: tuple[float, float, float], seed_deg: np.ndarray) -> np.ndarray:
        yaw = math.atan2(pos_m[1], pos_m[0])
        R_down = downward_grasp_rot(yaw_rad=yaw)
        q_deg, ok, pe, _ = self.kin.inverse_kinematics_deg(pos_m, target_rot=R_down, q_init_deg=seed_deg)
        if not ok:
            # Fallback to position-only if orientation is tight near boundary
            q_deg, _, _, _ = self.kin.inverse_kinematics_deg(pos_m, target_rot=None, q_init_deg=seed_deg)
        return q_deg

    def _append_segment(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        grip_from: float,
        grip_to: float,
        dur_s: float,
        phase: str,
        prop_name: str,
    ) -> None:
        traj_arm = plan_quintic_trajectory(q_from, q_to, dur_s, self.hz)
        traj_grip = plan_quintic_trajectory([grip_from], [grip_to], dur_s, self.hz)[:, 0]
        for a, g in zip(traj_arm, traj_grip):
            self._queue.append(PickPlaceStep(arm_deg=a, grip_deg=float(g), phase=phase, target_prop=prop_name))

    def _build_cycle_for_prop(self, idx: int) -> None:
        self._queue = []
        self._cursor = 0
        prop = self.props[idx]
        name = prop["name"]
        px, py, pz = prop["pick_pos_m"]
        tx, ty, tz = prop["place_pos_m"]

        # Grasp Z safely above table so fingertips wrap centered around object
        grasp_z = max(0.0155, pz + 0.0015)
        approach_z = grasp_z + 0.068
        carry_z = grasp_z + 0.082

        # Moderate compliant squeeze calibrated for v2 p09 fingers (32 mm contact @ 17.0 deg)
        size_mm = prop["size_mm"][0]
        grasp_deg = 19.5 if size_mm <= 32.5 else (18.2 if size_mm <= 34.5 else 17.0)
        open_deg = 2.0

        q_home = np.array(HOME_ARM_DEG, dtype=float)
        q_pick_app = self._solve_pose((px, py, approach_z), q_home)
        q_pick = self._solve_pose((px, py, grasp_z), q_pick_app)
        q_lift = self._solve_pose((px, py, carry_z), q_pick)
        q_place_app = self._solve_pose((tx, ty, carry_z), q_lift)
        q_place = self._solve_pose((tx, ty, grasp_z + 0.002), q_place_app)
        q_retract = self._solve_pose((tx, ty, approach_z), q_place)

        self._append_segment(q_home, q_pick_app, HOME_GRIP_DEG, open_deg, 1.0, "APPROACH", name)
        self._append_segment(q_pick_app, q_pick, open_deg, open_deg, 0.8, "DESCEND", name)
        self._append_segment(q_pick, q_pick, open_deg, grasp_deg, 0.9, "GRASP", name)
        self._append_segment(q_pick, q_lift, grasp_deg, grasp_deg, 0.9, "LIFT", name)
        self._append_segment(q_lift, q_place_app, grasp_deg, grasp_deg, 1.5, "CARRY", name)
        self._append_segment(q_place_app, q_place, grasp_deg, grasp_deg, 0.8, "PLACE_DESCEND", name)
        self._append_segment(q_place, q_place, grasp_deg, open_deg, 0.6, "RELEASE", name)
        self._append_segment(q_place, q_retract, open_deg, open_deg, 0.7, "RETRACT", name)
        self._append_segment(q_retract, q_home, open_deg, HOME_GRIP_DEG, 0.9, "HOME", name)

    def step(self) -> PickPlaceStep:
        if self._cursor >= len(self._queue):
            self.completed_cycles += 1
            if self.loop:
                self.prop_idx = (self.prop_idx + 1) % len(self.props)
                self._build_cycle_for_prop(self.prop_idx)
            else:
                return self._queue[-1]
        item = self._queue[self._cursor]
        self._cursor += 1
        return item

    def total_steps_in_cycle(self) -> int:
        return len(self._queue)
