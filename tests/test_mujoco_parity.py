"""MuJoCo Sim2Sim verification: 5-pose FK parity, RL env sanity & minimum-jerk PhysX grasp."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import ARM_JOINTS, HOME_ARM_DEG, HOME_GRIP_DEG, get_finger_joints
from control.kinematics import RK6Kinematics
from control.pick_and_place import PickAndPlaceStateMachine
from rl.rk6_mujoco_env import RK6MuJoCoEnv


def test_5pose_fk_parity(xml_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    kin = RK6Kinematics()
    tcp_id = model.site("tcp_site").id
    arm_qadr = [model.joint(j["name"]).qposadr[0] for j in ARM_JOINTS]

    poses = [
        ("zero", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("home", list(HOME_ARM_DEG)),
        ("asym_pick", [-26.0, 34.0, 62.0, 15.0, 80.0, -25.0]),
        ("asym_place", [28.0, 22.0, 74.0, -35.0, 78.0, 40.0]),
        ("reach_high", [-45.0, -20.0, 50.0, 60.0, -35.0, 90.0]),
    ]
    max_err_mm = 0.0
    for pname, q_deg in poses:
        mujoco.mj_resetData(model, data)
        for adr, val in zip(arm_qadr, q_deg):
            data.qpos[adr] = math.radians(val)
        mujoco.mj_forward(model, data)
        mj_tcp = data.site_xpos[tcp_id].copy()
        fk_tcp = kin.forward_kinematics_deg(q_deg)["tcp_pos"]
        err_mm = float(np.linalg.norm(mj_tcp - fk_tcp)) * 1000.0
        max_err_mm = max(max_err_mm, err_mm)
        print(f"  [MJ FK] {pname:12s} | err = {err_mm:.5f} mm")
        assert err_mm < 0.1, f"MuJoCo <-> FK error {err_mm:.4f} mm >= 0.1 mm on {pname}"
    print(f"[PASS] 5-pose MuJoCo <-> FK parity passed! Max error = {max_err_mm:.5f} mm")


def test_envs() -> None:
    for task in ("reach", "pick_place"):
        env = RK6MuJoCoEnv(task=task, domain_rand=True)
        obs, _ = env.reset(seed=42)
        assert obs.shape == (36,) and np.all(np.isfinite(obs))
        for _ in range(10):
            act = np.random.default_rng(1).uniform(-0.3, 0.3, size=7).astype(np.float32)
            obs, rew, term, trunc, info = env.step(act)
            assert obs.shape == (36,) and np.all(np.isfinite(obs)) and math.isfinite(rew)
        print(f"[PASS] RK6MuJoCoEnv(task={task}) reset/step OK (obs=36, rew={rew:.3f})")


def test_quintic_pick_and_place_physics(xml_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    arm_names = [j["name"] for j in ARM_JOINTS]
    f_names = [fj["name"] for fj in get_finger_joints()]
    arm_qadr = [model.joint(n).qposadr[0] for n in arm_names]
    f_qadr = [model.joint(n).qposadr[0] for n in f_names]
    cam_qadr = model.joint("j_gripper_cam").qposadr[0]
    cube_qadr = model.joint("cube_red_free").qposadr[0]

    mujoco.mj_resetData(model, data)
    for adr, val in zip(arm_qadr, HOME_ARM_DEG):
        data.qpos[adr] = math.radians(val)
    for adr in f_qadr:
        data.qpos[adr] = math.radians(HOME_GRIP_DEG)
    data.qpos[cam_qadr] = math.radians(HOME_GRIP_DEG * 2.5)
    mujoco.mj_forward(model, data)

    sm = PickAndPlaceStateMachine(hz=60.0, loop=False)
    total_steps = sm.total_steps_in_cycle() + 30
    z_peak = -1.0
    y_final = -1.0
    for _ in range(total_steps):
        pstep = sm.step()
        for i in range(6):
            data.ctrl[i] = math.radians(float(pstep.arm_deg[i]))
        g_rad = math.radians(float(pstep.grip_deg))
        data.ctrl[6] = min(math.radians(90.0), g_rad * 2.5)
        data.ctrl[7] = g_rad
        data.ctrl[8] = g_rad
        data.ctrl[9] = g_rad
        # 60 Hz step -> 4 substeps of 240 Hz MuJoCo
        for _ in range(4):
            mujoco.mj_step(model, data)
        cpos = data.qpos[cube_qadr : cube_qadr + 3]
        z_peak = max(z_peak, float(cpos[2]))
        y_final = float(cpos[1])

    print(f"[PASS] MuJoCo quintic Pick&Place cube_red: z_peak={z_peak:.4f} m, y_final={y_final:.4f} m")
    assert z_peak >= 0.055, f"cube_red NOT lifted in MuJoCo! z_peak={z_peak:.4f}"
    assert y_final >= 0.045, f"cube_red NOT placed in MuJoCo! y_final={y_final:.4f}"


def main() -> None:
    xml_path = ROOT_DIR / "rl" / "rk6_3f.xml"
    if not xml_path.exists():
        from rl.build_mujoco_model import build_mujoco_model

        xml_path = build_mujoco_model()
    test_5pose_fk_parity(xml_path)
    test_envs()
    test_quintic_pick_and_place_physics(xml_path)
    print("[MUJOCO PARITY] ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
