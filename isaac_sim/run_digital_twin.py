"""NVIDIA Isaac Sim 6.2 Digital Twin for RK6-3F 6-DOF 3-Finger Robotic Arm."""

from __future__ import annotations

import os

# Enforce NVIDIA RTX offload on hybrid systems BEFORE importing SimulationApp
os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")
os.environ.setdefault("__VK_LAYER_NV_optimus", "NVIDIA_only")
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    ARM_JOINTS,
    CAM_HUB_JOINT,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
    PICK_PAD_POS_M,
    PLACE_TRAY_POS_M,
    UDP_COMMAND_PORT,
    UDP_DASHBOARD_PORT,
    UDP_TELEMETRY_PORT,
    WORKBENCH_CENTER_M,
    WORKBENCH_PROPS,
    WORKBENCH_SIZE_M,
)
from control.kinematics import RK6Kinematics, downward_grasp_rot
from control.pick_and_place import PickAndPlaceStateMachine
from control.protocol import UdpJsonPublisher, UdpJsonReceiver
from control.serial_bridge import ArduinoSerialBridge
from rl.policy import SmoothActionFilter, build_observation, load_policy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RK6-3F Isaac Sim 6.2 Digital Twin")
    p.add_argument("--headless", action="store_true", help="Run without GUI window")
    p.add_argument(
        "--mode",
        choices=["demo", "manual", "ik", "verify", "policy_reach", "policy_pick", "verify_policy"],
        default="demo",
    )
    p.add_argument(
        "--policy",
        default=str(ROOT_DIR / "rl" / "checkpoints" / "rk6_smooth_policy.pt"),
        help="Path to trained RK6 smooth policy checkpoint (.pt)",
    )
    p.add_argument("--udp-host", default="127.0.0.1")
    p.add_argument("--udp-port", type=int, default=UDP_TELEMETRY_PORT)
    p.add_argument("--cmd-port", type=int, default=UDP_COMMAND_PORT)
    p.add_argument("--serial", default="", help="Optional serial port (e.g. /dev/ttyUSB0)")
    p.add_argument("--max-steps", type=int, default=0, help="Optional step cap for non-verify runs")
    p.add_argument("--fps", type=float, default=60.0, help="Target real-time step rate for live modes (0 disables pacing)")
    return p.parse_args()


def _create_box_prim(stage, path: str, size_m: tuple[float, float, float], pos_m: tuple[float, float, float], color_rgb: tuple[float, float, float], static: bool = True, mass_kg: float = 0.05, phys_mat=None):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*pos_m))
    cube.AddScaleOp().Set(Gf.Vec3f(*size_m))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])

    # Visual shader
    mat = UsdShade.Material.Define(stage, f"{path}_Mat")
    sh = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    cube.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
    cube.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    if phys_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(phys_mat, materialPurpose="physics")

    if not static:
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        m = UsdPhysics.MassAPI.Apply(cube.GetPrim())
        m.CreateMassAttr(mass_kg)
    return cube


def _create_cylinder_prim(stage, path: str, dia_m: float, h_m: float, pos_m: tuple[float, float, float], color_rgb: tuple[float, float, float], mass_kg: float, phys_mat=None):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(dia_m / 2.0)
    cyl.CreateHeightAttr(h_m)
    cyl.CreateAxisAttr("Z")
    cyl.AddTranslateOp().Set(Gf.Vec3d(*pos_m))
    cyl.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])

    mat = UsdShade.Material.Define(stage, f"{path}_Mat")
    sh = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(mat)

    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    cyl.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
    cyl.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    if phys_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(phys_mat, materialPurpose="physics")
    UsdPhysics.RigidBodyAPI.Apply(cyl.GetPrim())
    m = UsdPhysics.MassAPI.Apply(cyl.GetPrim())
    m.CreateMassAttr(mass_kg)
    return cyl


def build_stage(stage) -> None:
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    # PhysicsScene at 60 Hz with CCD for crisp finger grasping
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.Int).Set(60)
    scene.GetPrim().CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)

    # Lighting
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(850.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(2000.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 25.0, 35.0))

    # High-friction physics material for bench & props
    grip_mat = UsdShade.Material.Define(stage, "/World/Looks/PropFrictionMat")
    pm = UsdPhysics.MaterialAPI.Apply(grip_mat.GetPrim())
    pm.CreateStaticFrictionAttr(1.5)
    pm.CreateDynamicFrictionAttr(1.3)
    pm.CreateRestitutionAttr(0.02)

    # Static workbench table (top surface at z = 0.0)
    _create_box_prim(stage, "/World/Workbench", WORKBENCH_SIZE_M, WORKBENCH_CENTER_M, (0.20, 0.22, 0.25), static=True, phys_mat=grip_mat)

    # Visual Pick Pad & Place Tray markers (thin non-colliding markers on z=0.0005)
    for mname, pos, col in [
        ("PickPad", PICK_PAD_POS_M, (0.14, 0.36, 0.22)),
        ("PlaceTray", PLACE_TRAY_POS_M, (0.16, 0.28, 0.44)),
    ]:
        pad = UsdGeom.Cube.Define(stage, f"/World/{mname}")
        pad.CreateSizeAttr(1.0)
        pad.AddTranslateOp().Set(Gf.Vec3d(pos[0], pos[1], 0.0004))
        pad.AddScaleOp().Set(Gf.Vec3f(0.11, 0.12, 0.0008))
        pad.CreateDisplayColorAttr([Gf.Vec3f(*col)])

    # Non-colliding translucent green AI Reach Target sphere (hidden underground unless policy_reach is active)
    rt = UsdGeom.Sphere.Define(stage, "/World/ReachTarget")
    rt.CreateRadiusAttr(0.012)
    rt.AddTranslateOp().Set(Gf.Vec3d(0.165, 0.0, -0.50))
    rt_mat = UsdShade.Material.Define(stage, "/World/ReachTarget_Mat")
    rt_sh = UsdShade.Shader.Define(stage, f"{rt_mat.GetPath()}/Shader")
    rt_sh.CreateIdAttr("UsdPreviewSurface")
    rt_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.15, 0.90, 0.45))
    rt_sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.55)
    rt_mat.CreateSurfaceOutput().ConnectToSource(rt_sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(rt.GetPrim()).Bind(rt_mat)

    # Reference RK6-3F OpenUSD articulation
    robot_usda = str(ROOT_DIR / "robot" / "usd" / "rk6_3f.usda")
    robot_prim = stage.DefinePrim("/World/RK6_3F", "Xform")
    robot_prim.GetReferences().AddReference(robot_usda)

    # Dynamic rigid props
    for prop in WORKBENCH_PROPS:
        p_path = f"/World/Props/{prop['name']}"
        sx, sy, sz = [v * 0.001 for v in prop["size_mm"]]
        pos = prop["pick_pos_m"]
        if prop["shape"] == "cube":
            _create_box_prim(stage, p_path, (sx, sy, sz), pos, prop["color_rgb"], static=False, mass_kg=prop["mass_kg"], phys_mat=grip_mat)
        else:
            _create_cylinder_prim(stage, p_path, sx, sz, pos, prop["color_rgb"], mass_kg=prop["mass_kg"], phys_mat=grip_mat)


def main() -> int:
    args = parse_args()

    from isaacsim import SimulationApp

    app_cfg = {
        "headless": args.headless,
        "width": 1280,
        "height": 800,
    }
    if not args.headless:
        app_cfg["renderer"] = "RayTracedLighting"
        app_cfg["anti_aliasing"] = 3

    simulation_app = SimulationApp(app_cfg)

    try:
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        if not args.headless:
            from isaacsim.core.rendering_manager import ViewportManager

        usd_ctx = omni.usd.get_context()
        usd_ctx.new_stage()
        stage = usd_ctx.get_stage()
        build_stage(stage)

        if not args.headless:
            ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[0.46, -0.34, 0.34], target=[0.12, 0.0, 0.11])

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        for _ in range(4):
            simulation_app.update()

        art = Articulation("/World/RK6_3F")
        prop_prims = {p["name"]: RigidPrim(f"/World/Props/{p['name']}") for p in WORKBENCH_PROPS}

        # Wait briefly until physics tensor entity is valid
        for _ in range(15):
            if art.is_physics_tensor_entity_valid():
                break
            simulation_app.update()
        assert art.is_physics_tensor_entity_valid(), "Articulation tensor entity failed to initialize!"

        dof_names = art.dof_names
        dof_idx = {name: i for i, name in enumerate(dof_names)}
        num_dofs = art.num_dofs
        print(f"[ISAAC] Initialized RK6-3F with {num_dofs} DOFs: {dof_names}")
        assert num_dofs == 10, f"Expected 10 DOFs, got {num_dofs}"

        def _build_target_rad(arm_deg: np.ndarray | list[float], grip_deg: float) -> np.ndarray:
            vec = np.zeros((1, num_dofs), dtype=np.float32)
            for jdef, val_deg in zip(ARM_JOINTS, arm_deg):
                vec[0, dof_idx[jdef["name"]]] = math.radians(float(val_deg))
            g_rad = math.radians(float(grip_deg))
            for f_name in ("j7_finger_1", "j7_finger_2", "j7_finger_3"):
                vec[0, dof_idx[f_name]] = g_rad
            vec[0, dof_idx[CAM_HUB_JOINT["name"]]] = min(math.radians(90.0), g_rad * 2.5)
            return vec

        # Set initial state cleanly to HOME pose
        home_rad = _build_target_rad(HOME_ARM_DEG, HOME_GRIP_DEG)
        art.set_dof_positions(home_rad)
        art.set_dof_position_targets(home_rad)
        for _ in range(10):
            simulation_app.update()

        kin = RK6Kinematics()
        sm = PickAndPlaceStateMachine(hz=60.0, loop=(args.mode != "verify"))
        pub = UdpJsonPublisher(host=args.udp_host, port=args.udp_port, extra_ports=[UDP_DASHBOARD_PORT])
        cmd_rx = UdpJsonReceiver(host="127.0.0.1", port=args.cmd_port)
        serial_bridge = ArduinoSerialBridge(port=args.serial or None)

        from pxr import Gf, UsdGeom
        import torch

        policy_device = "cuda" if torch.cuda.is_available() else "cpu"
        policy_model = policy_norm = None
        policy_path = Path(args.policy)
        if policy_path.exists():
            policy_model, policy_norm, p_meta = load_policy(policy_path, device=policy_device)
            print(f"[ISAAC POLICY] Loaded {policy_path.name} on {policy_device} (meta={p_meta})")
        elif args.mode in ("policy_reach", "policy_pick", "verify_policy"):
            raise FileNotFoundError(f"Policy checkpoint required for --mode {args.mode}: {policy_path}")

        policy_filter = SmoothActionFilter()
        policy_filter.reset(np.radians(list(HOME_ARM_DEG) + [HOME_GRIP_DEG]))
        reach_prim = stage.GetPrimAtPath("/World/ReachTarget")
        reach_t_op = UsdGeom.Xformable(reach_prim).GetOrderedXformOps()[0]
        custom_reach_target: np.ndarray | None = None
        prev_q7 = np.radians(list(HOME_ARM_DEG) + [HOME_GRIP_DEG]).astype(np.float32)

        init_mode = "demo" if args.mode == "verify" else ("policy_reach" if args.mode == "verify_policy" else args.mode)
        state = {
            "mode": init_mode,
            "arm_deg": np.array(HOME_ARM_DEG, dtype=float),
            "grip_deg": float(HOME_GRIP_DEG),
            "phase": "HOME",
        }

        def _sync_policy_filter() -> None:
            q_cur = np.radians(list(state["arm_deg"]) + [state["grip_deg"]]).astype(np.float32)
            policy_filter.reset(q_cur)
            prev_q7[:] = q_cur

        def _reset_scene() -> None:
            sm.reset(0)
            state["arm_deg"] = np.array(HOME_ARM_DEG, dtype=float)
            state["grip_deg"] = float(HOME_GRIP_DEG)
            for p in WORKBENCH_PROPS:
                rp = prop_prims[p["name"]]
                rp.set_world_poses(
                    positions=np.array([p["pick_pos_m"]], dtype=np.float32),
                    orientations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )
                rp.set_velocities(
                    linear_velocities=np.zeros((1, 3), dtype=np.float32),
                    angular_velocities=np.zeros((1, 3), dtype=np.float32),
                )
            hr = _build_target_rad(HOME_ARM_DEG, HOME_GRIP_DEG)
            art.set_dof_positions(hr)
            art.set_dof_velocities(np.zeros((1, num_dofs), dtype=np.float32))
            art.set_dof_position_targets(hr)
            _sync_policy_filter()

        ui_panel = None
        if not args.headless:
            from isaac_sim.isaac_ui import RK6IsaacUI

            def _on_mode(m: str) -> None:
                state["mode"] = m

            def _on_joints(arm: list[float], g: float) -> None:
                state["arm_deg"] = np.array(arm, dtype=float)
                state["grip_deg"] = float(g)
                state["phase"] = "MANUAL"

            def _on_ik(xyz: list[float]) -> None:
                yaw = math.atan2(xyz[1], xyz[0]) if abs(xyz[0]) + abs(xyz[1]) > 1e-4 else 0.0
                q_sol, _, _, _ = kin.inverse_kinematics_deg(xyz, target_rot=downward_grasp_rot(yaw), q_init_deg=state["arm_deg"])
                state["arm_deg"] = q_sol
                state["phase"] = "IK_TARGET"

            ui_panel = RK6IsaacUI(_on_mode, _on_joints, _on_ik, _reset_scene)

        # Verification metrics for --mode verify & --mode verify_policy
        cube_z_init = None
        cube_z_peak = -1.0
        cube_y_final = -1.0
        fk_errors_m: list[float] = []
        reach_dists_m: list[float] = []
        jerk_hist: list[float] = []
        min_pick_d_tcp = 999.0
        pick_z_peak = -1.0
        pick_cube_y_final = -1.0
        pick_cube_z_final = -1.0
        pick_max_grip_deg = 0.0
        cyl_blue_max_disp_mm = 0.0
        puck_yellow_max_disp_mm = 0.0
        cyl_blue_init = np.array(WORKBENCH_PROPS[1]["pick_pos_m"], dtype=np.float32)
        puck_yellow_init = np.array(WORKBENCH_PROPS[2]["pick_pos_m"], dtype=np.float32)
        step_count = 0
        verify_target_steps = sm.total_steps_in_cycle() + 45
        verify_policy_reach_steps = 240
        verify_policy_total_steps = verify_policy_reach_steps + 560
        target_dt = 0.0 if (args.mode in ("verify", "verify_policy") or args.fps <= 0.0) else (1.0 / float(args.fps))
        active_reach_target: list[float] | None = None

        try:
            while simulation_app.is_running():
                step_t0 = time.perf_counter()
                # Poll incoming UDP control commands
                cmd = cmd_rx.poll_latest()
                if cmd is not None:
                    c_type = cmd.get("cmd")
                    if c_type == "set_mode" and cmd.get("mode") in ("demo", "manual", "ik", "policy_reach", "policy_pick"):
                        state["mode"] = cmd["mode"]
                        if cmd["mode"] in ("policy_reach", "policy_pick"):
                            _sync_policy_filter()
                    elif c_type == "set_reach_target" and "pos_m" in cmd:
                        custom_reach_target = np.asarray(cmd["pos_m"], dtype=np.float32)
                        if state["mode"] != "policy_reach":
                            state["mode"] = "policy_reach"
                            _sync_policy_filter()
                    elif c_type == "set_joints":
                        state["mode"] = "manual"
                        if "arm_deg" in cmd and len(cmd["arm_deg"]) == 6:
                            state["arm_deg"] = kin.clamp_deg(cmd["arm_deg"])
                        if "grip_deg" in cmd:
                            state["grip_deg"] = float(max(0.0, min(36.0, cmd["grip_deg"])))
                        state["phase"] = "MANUAL_UDP"
                    elif c_type == "set_ik" and "pos_m" in cmd:
                        state["mode"] = "ik"
                        pos = cmd["pos_m"]
                        yaw = math.atan2(pos[1], pos[0]) if abs(pos[0]) + abs(pos[1]) > 1e-4 else 0.0
                        q_sol, _, _, _ = kin.inverse_kinematics_deg(pos, target_rot=downward_grasp_rot(yaw), q_init_deg=state["arm_deg"])
                        state["arm_deg"] = q_sol
                        if "grip_deg" in cmd:
                            state["grip_deg"] = float(max(0.0, min(36.0, cmd["grip_deg"])))
                        state["phase"] = "IK_UDP"
                    elif c_type == "reset":
                        _reset_scene()

                if args.mode == "verify_policy" and step_count == verify_policy_reach_steps:
                    _reset_scene()
                    for _ in range(4):
                        simulation_app.update()
                    state["mode"] = "policy_pick"
                    _sync_policy_filter()

                if state["mode"] == "demo":
                    active_reach_target = None
                    pstep = sm.step()
                    state["arm_deg"] = pstep.arm_deg
                    state["grip_deg"] = pstep.grip_deg
                    state["phase"] = f"{pstep.phase}:{pstep.target_prop}"
                elif state["mode"] in ("policy_reach", "policy_pick") and policy_model is not None:
                    if step_count % 2 == 0:
                        cur_q_all = art.get_dof_positions().numpy()[0]
                        cur_q7 = np.array(
                            [float(cur_q_all[dof_idx[j["name"]]]) for j in ARM_JOINTS]
                            + [float(cur_q_all[dof_idx["j7_finger_1"]])],
                            dtype=np.float32,
                        )
                        cur_qd7 = (cur_q7 - prev_q7) * 30.0
                        prev_q7[:] = cur_q7
                        fk_now = kin.forward_kinematics(cur_q7[:6])
                        if state["mode"] == "policy_reach":
                            if custom_reach_target is not None:
                                t_pos = custom_reach_target
                            else:
                                t_sec = step_count / 60.0
                                t_pos = (
                                    np.array([0.165, 0.0, 0.095], dtype=np.float32)
                                    + np.array([0.032, 0.068, 0.032], dtype=np.float32)
                                    * np.sin(np.array([0.65, 0.90, 0.75], dtype=np.float32) * t_sec)
                                ).astype(np.float32)
                            reach_t_op.Set(Gf.Vec3d(float(t_pos[0]), float(t_pos[1]), float(t_pos[2])))
                            active_reach_target = [round(float(v), 5) for v in t_pos]
                            obs_v = build_observation(
                                cur_q7, cur_qd7, policy_filter.a_filt, fk_now["tcp_pos"], fk_now["tcp_rot"],
                                t_pos, np.zeros(3, dtype=np.float32), 0.0,
                            )
                            reach_dists_m.append(float(np.linalg.norm(t_pos - fk_now["tcp_pos"])))
                            state["phase"] = "AI_REACH"
                        else:
                            active_reach_target = None
                            reach_t_op.Set(Gf.Vec3d(0.165, 0.0, -0.50))
                            c_pos_w, _ = prop_prims["cube_red"].get_world_poses()
                            c_pos = c_pos_w.numpy()[0].astype(np.float32)
                            g_pos = np.array(WORKBENCH_PROPS[0]["place_pos_m"], dtype=np.float32)
                            obs_v = build_observation(
                                cur_q7, cur_qd7, policy_filter.a_filt, fk_now["tcp_pos"], fk_now["tcp_rot"],
                                c_pos, g_pos, 1.0,
                            )
                            min_pick_d_tcp = min(min_pick_d_tcp, float(np.linalg.norm(c_pos - fk_now["tcp_pos"])))
                            pick_z_peak = max(pick_z_peak, float(c_pos[2]))
                            state["phase"] = "AI_PICK_PLACE:cube_red"

                        obs_n = torch.from_numpy(policy_norm.normalize(obs_v)).unsqueeze(0).to(policy_device)
                        act_t, _, _ = policy_model.act(obs_n, deterministic=True)
                        q_tgt7, _, jerk_sq = policy_filter.step(act_t.squeeze(0).cpu().numpy())
                        jerk_hist.append(jerk_sq)
                        state["arm_deg"] = np.degrees(q_tgt7[:6])
                        state["grip_deg"] = float(np.degrees(q_tgt7[6]))
                else:
                    active_reach_target = None
                    reach_t_op.Set(Gf.Vec3d(0.165, 0.0, -0.50))

                target_rad = _build_target_rad(state["arm_deg"], state["grip_deg"])
                art.set_dof_position_targets(target_rad)
                simulation_app.update()
                step_count += 1

                # Read simulated DOF & prop states
                sim_q_rad = art.get_dof_positions().numpy()[0]
                assert not np.any(np.isnan(sim_q_rad)), "NaN detected in simulated DOF positions!"

                joints_deg = {name: round(math.degrees(float(sim_q_rad[idx])), 3) for name, idx in dof_idx.items()}
                sim_arm_rad = [float(sim_q_rad[dof_idx[j["name"]]]) for j in ARM_JOINTS]
                fk_sim = kin.forward_kinematics(sim_arm_rad)
                fk_cmd = kin.forward_kinematics_deg(state["arm_deg"])
                fk_errors_m.append(float(np.linalg.norm(fk_sim["tcp_pos"] - fk_cmd["tcp_pos"])))

                props_tel = {}
                for pname, rp in prop_prims.items():
                    pos_w, quat_wxyz = rp.get_world_poses()
                    p_arr = pos_w.numpy()[0].tolist()
                    q_wxyz = quat_wxyz.numpy()[0].tolist()
                    props_tel[pname] = {
                        "pos_m": [round(v, 5) for v in p_arr],
                        "quat_xyzw": [round(q_wxyz[1], 5), round(q_wxyz[2], 5), round(q_wxyz[3], 5), round(q_wxyz[0], 5)],
                    }

                if cube_z_init is None:
                    cube_z_init = props_tel["cube_red"]["pos_m"][2]
                cube_z_peak = max(cube_z_peak, props_tel["cube_red"]["pos_m"][2])
                cube_y_final = props_tel["cube_red"]["pos_m"][1]
                if args.mode == "verify_policy" and step_count >= verify_policy_reach_steps:
                    c_p = props_tel["cube_red"]["pos_m"]
                    b_p = props_tel["cyl_blue"]["pos_m"]
                    y_p = props_tel["puck_yellow"]["pos_m"]
                    pick_z_peak = max(pick_z_peak, float(c_p[2]))
                    pick_cube_y_final = float(c_p[1])
                    pick_cube_z_final = float(c_p[2])
                    pick_max_grip_deg = max(pick_max_grip_deg, float(joints_deg["j7_finger_1"]))
                    cyl_blue_max_disp_mm = max(
                        cyl_blue_max_disp_mm,
                        float(np.linalg.norm(np.array(b_p, dtype=np.float32) - cyl_blue_init)) * 1000.0,
                    )
                    puck_yellow_max_disp_mm = max(
                        puck_yellow_max_disp_mm,
                        float(np.linalg.norm(np.array(y_p, dtype=np.float32) - puck_yellow_init)) * 1000.0,
                    )
                if args.mode == "verify" and step_count % 30 == 0:
                    print(
                        f"  [VERIFY step={step_count:3d}] {state['phase']:18s} | "
                        f"cube={props_tel['cube_red']['pos_m']} | grip={joints_deg['j7_finger_1']:.1f}deg"
                    )

                pub.publish_state(
                    joints_deg=joints_deg,
                    tcp_pos_m=[round(float(v), 5) for v in fk_sim["tcp_pos"]],
                    mode=state["mode"],
                    phase=state["phase"],
                    props=props_tel,
                    extra={"reach_target_m": active_reach_target},
                )

                if args.serial:
                    serial_bridge.send_pose([joints_deg[j["name"]] for j in ARM_JOINTS], joints_deg["j7_finger_1"])

                if ui_panel is not None and step_count % 6 == 0:
                    ui_panel.set_status(f"Mode: {state['mode']} | {state['phase']}")

                if target_dt > 0.0:
                    rem = target_dt - (time.perf_counter() - step_t0)
                    if rem > 0.0005:
                        time.sleep(rem)

                if args.mode == "verify" and step_count >= verify_target_steps:
                    break
                if args.mode == "verify_policy" and step_count >= verify_policy_total_steps:
                    break
                if args.max_steps > 0 and step_count >= args.max_steps:
                    break
        finally:
            pub.close()
            cmd_rx.close()
            serial_bridge.close()

        if args.mode == "verify_policy":
            mean_jerk = float(np.mean(jerk_hist)) if jerk_hist else 0.0
            mean_reach_mm = float(np.mean(reach_dists_m)) * 1000.0 if reach_dists_m else 999.0
            pol_report = {
                "dofs": num_dofs,
                "steps_executed": step_count,
                "reach_mean_dist_mm": round(mean_reach_mm, 2),
                "pick_min_tcp_dist_mm": round(min_pick_d_tcp * 1000.0, 2),
                "pick_cube_z_peak_m": round(float(pick_z_peak), 4),
                "pick_cube_y_final_m": round(float(pick_cube_y_final), 4),
                "pick_cube_z_final_m": round(float(pick_cube_z_final), 4),
                "pick_max_grip_deg": round(float(pick_max_grip_deg), 2),
                "cyl_blue_max_disp_mm": round(float(cyl_blue_max_disp_mm), 2),
                "puck_yellow_max_disp_mm": round(float(puck_yellow_max_disp_mm), 2),
                "mean_jerk_sq": round(mean_jerk, 5),
            }
            print("[ISAAC POLICY VERIFY REPORT]", json.dumps(pol_report, indent=2))
            assert mean_jerk < 0.20, f"Policy jerk too high: {mean_jerk}"
            assert mean_reach_mm < 20.0, f"Policy Reach error too high: {mean_reach_mm:.2f} mm"
            assert 0.065 <= pick_z_peak <= 0.25, f"Stage 2 cube_red lift out of bounds! z_peak={pick_z_peak:.4f} m"
            assert pick_cube_y_final >= 0.055, f"Stage 2 cube_red did not reach PlaceTray! y_final={pick_cube_y_final:.4f} m"
            assert 0.010 <= pick_cube_z_final <= 0.030, f"Stage 2 cube_red final Z invalid! z_final={pick_cube_z_final:.4f} m"
            assert cyl_blue_max_disp_mm < 15.0, f"Stage 2 knocked cyl_blue! disp={cyl_blue_max_disp_mm:.2f} mm"
            assert puck_yellow_max_disp_mm < 15.0, f"Stage 2 knocked puck_yellow! disp={puck_yellow_max_disp_mm:.2f} mm"
            print("[ISAAC POLICY VERIFY] SMOOTH POLICY DEPLOYMENT PASSED!")

        if args.mode == "verify":
            mean_track_mm = float(np.mean(fk_errors_m)) * 1000.0
            report = {
                "dofs": num_dofs,
                "steps_executed": step_count,
                "cube_z_init_m": round(float(cube_z_init or 0.0), 4),
                "cube_z_peak_m": round(float(cube_z_peak), 4),
                "cube_y_final_m": round(float(cube_y_final), 4),
                "mean_tcp_tracking_err_mm": round(mean_track_mm, 3),
            }
            print("[ISAAC VERIFY REPORT]", json.dumps(report, indent=2))
            assert cube_z_peak >= 0.050, f"cube_red was NOT lifted enough! z_peak={cube_z_peak:.4f} m"
            assert cube_y_final >= 0.045, f"cube_red did NOT reach target tray! y_final={cube_y_final:.4f} m"
            print("[ISAAC VERIFY] ALL PHYSICS PICK-AND-PLACE ASSERTIONS PASSED!")

        simulation_app.close()
        return 0
    except BaseException:
        print("[ISAAC FATAL EXCEPTION]\n" + traceback.format_exc(), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    raise SystemExit(main())
