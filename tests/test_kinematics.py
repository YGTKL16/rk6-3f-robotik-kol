"""Tests for RK6Kinematics FK/IK accuracy, joint limits, and Pick-and-Place trajectories."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import HOME_ARM_DEG, WORKBENCH_PROPS
from control.kinematics import RK6Kinematics, downward_grasp_rot, rotation_error_vec
from control.pick_and_place import PickAndPlaceStateMachine


def test_fk_home_downward() -> None:
    kin = RK6Kinematics()
    fk = kin.forward_kinematics_deg(HOME_ARM_DEG)
    z_palm_world = fk["tcp_rot"][:, 2]
    assert np.allclose(z_palm_world, [0.0, 0.0, -1.0], atol=1e-6), f"Home palm Z not downward: {z_palm_world}"
    print(f"  [KIN] Home TCP pos: {np.round(fk['tcp_pos'], 4)} m (palm -Z aligned)")


def test_ik_50_workbench_poses() -> None:
    kin = RK6Kinematics()
    rng = np.random.default_rng(42)
    max_pe = 0.0
    max_re = 0.0

    for idx in range(50):
        # Sample reachable workbench targets: radius 0.12..0.20 m, yaw -65..+65 deg, z 0.015..0.11 m
        r = rng.uniform(0.12, 0.20)
        yaw = math.radians(rng.uniform(-65.0, 65.0))
        z = rng.uniform(0.015, 0.11)
        pos = np.array([r * math.cos(yaw), r * math.sin(yaw), z])
        R_des = downward_grasp_rot(yaw_rad=yaw)

        q_sol, ok, pe, re = kin.inverse_kinematics(pos, target_rot=R_des)
        assert ok, f"IK failed at sample {idx}: pos={pos}, pe={pe:.5f}, re={re:.5f}"
        assert pe < 5e-4, f"Position error {pe*1000:.3f} mm >= 0.5 mm at {idx}"
        assert re < math.radians(0.5), f"Rot error {math.degrees(re):.3f} deg >= 0.5 deg at {idx}"

        # Joint limits check
        assert np.all(q_sol >= kin.limits_rad[:, 0] - 1e-6)
        assert np.all(q_sol <= kin.limits_rad[:, 1] + 1e-6)

        # Re-verify FK independently
        fk = kin.forward_kinematics(q_sol)
        pe_chk = float(np.linalg.norm(pos - fk["tcp_pos"]))
        re_chk = float(np.linalg.norm(rotation_error_vec(fk["tcp_rot"], R_des)))
        max_pe = max(max_pe, pe_chk)
        max_re = max(max_re, re_chk)

    print(f"  [KIN] 50-pose IK roundtrip: max pos err = {max_pe*1000:.4f} mm | max rot err = {math.degrees(max_re):.4f} deg (PASSED)")


def test_pick_and_place_trajectories() -> None:
    kin = RK6Kinematics()
    sm = PickAndPlaceStateMachine(hz=60.0, loop=True)

    for p_idx, prop in enumerate(WORKBENCH_PROPS):
        sm.reset(prop_idx=p_idx)
        n_steps = sm.total_steps_in_cycle()
        assert n_steps > 200, f"Too few steps for {prop['name']}"
        prev_arm = None
        min_tcp_z = 999.0
        phase_seen = set()

        for _ in range(n_steps):
            st = sm.step()
            phase_seen.add(st.phase)
            # Limits check
            assert np.all(st.arm_deg >= kin.limits_deg[:, 0] - 1e-4)
            assert np.all(st.arm_deg <= kin.limits_deg[:, 1] + 1e-4)
            assert 0.0 <= st.grip_deg <= 36.0
            if prev_arm is not None:
                step_delta = float(np.max(np.abs(st.arm_deg - prev_arm)))
                assert step_delta < 6.0, f"Jerky step {step_delta:.2f} deg in {prop['name']} ({st.phase})"
            prev_arm = st.arm_deg.copy()
            fk = kin.forward_kinematics_deg(st.arm_deg)
            min_tcp_z = min(min_tcp_z, float(fk["tcp_pos"][2]))

        assert {"APPROACH", "DESCEND", "GRASP", "LIFT", "CARRY", "PLACE_DESCEND", "RELEASE", "HOME"}.issubset(phase_seen)
        assert min_tcp_z >= 0.014, f"TCP hits table for {prop['name']}: min_z={min_tcp_z:.4f}"
        print(f"  [KIN] Pick&Place {prop['name']:12s}: {n_steps} steps, min_tcp_z={min_tcp_z*1000:.1f} mm (PASSED)")


if __name__ == "__main__":
    print("[TEST] Running Kinematics & Pick-and-Place verification...")
    test_fk_home_downward()
    test_ik_50_workbench_poses()
    test_pick_and_place_trajectories()
    print("[TEST] ALL KINEMATICS TESTS PASSED!")
